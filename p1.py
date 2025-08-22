from tkinter import *
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from tkinter import messagebox
import re
import requests

root = Tk()
root.title("Weather Predictor by Purvi Kapadia")
root.geometry("700x670+15+15")
f1 = ("Sans Serif", 18, "bold")
f2 = ("Sans Serif", 20, "bold")
bg = PhotoImage(file="E:\kamal sir\machine learning sept 2023\internship\weather_prediction_project\img.png")
label1 = Label(root, image=bg)
label1.place(x=0, y=0)
root.iconbitmap("E:\kamal sir\machine learning sept 2023\internship\weather_prediction_project\weather.ico")

# live location (using api method)
fl = ("Arial", 15, "bold")
lab_loc = Label(root, text="Location:", font=fl)
lab_loc.place(x=1200, y=600)
wa = "https://ipinfo.io/"
res = requests.get(wa)
data = res.json()
loc = data["city"]
lab_ans_loc = Label(root, text="", font=fl)
lab_ans_loc.configure(text=loc)
lab_ans_loc.place(x=1300, y=600)

lab_precipitation = Label(root, text="Enter Precipitation Rate:", font=f1)
lab_precipitation.place(x=700, y=110)
ent_precipitation = Entry(root, font=f1)
ent_precipitation.place(x=700, y=160)

lab_wind = Label(root, text="Enter Wind Rate:", font=f1)
lab_wind.place(x=700, y=210)
ent_wind = Entry(root, font=f1)
ent_wind.place(x=700, y=260)

lab_temp_max = Label(root, text="Enter Max Temp:", font=f1)
lab_temp_max.place(x=700, y=310)
ent_temp_max = Entry(root, font=f1)
ent_temp_max.place(x=700, y=360)

lab_temp_min = Label(root, text="Enter Min Temp:", font=f1)
lab_temp_min.place(x=700, y=410)
ent_temp_min = Entry(root, font=f1)
ent_temp_min.place(x=700, y=460)

# set focus on the first input field
ent_precipitation.focus_set()

# load your new dataset
data = pd.read_csv(r"E:\kamal sir\machine learning sept 2023\internship\weather_prediction_project\seattle-weather.csv")

# features
features = data[['precipitation', 'wind', 'temp_max', 'temp_min']]

# target variable
weather = data['weather']

# handle categorical data
weather_encoded = pd.get_dummies(weather, drop_first=True)

# split the data into training and testing set
x_train, x_test, y_train, y_test = train_test_split(features, weather_encoded, test_size=0.2, random_state=0)

# create and fit the model
model = DecisionTreeClassifier()
model.fit(x_train, y_train)

# print the training score
training_score = model.score(x_train, y_train)
print(f"Training Score: {training_score}")

def find():
    try:
        # retrieve input values
        precipitation_str = ent_precipitation.get()
        wind_str = ent_wind.get()
        temp_max_str = ent_temp_max.get()
        temp_min_str = ent_temp_min.get()

        # validation: check for null or empty values
        if not all([precipitation_str, wind_str, temp_max_str, temp_min_str]):
            raise ValueError("Invalid input values. Please enter numbers without spaces.")

        # validation: check if the input contains only valid numeric values
        if not all(re.match(r'^-?\d+\.?\d*$', value) for value in [precipitation_str, wind_str, temp_max_str, temp_min_str]):
            raise ValueError("Invalid input values. Please enter valid numbers.")

        # convert input values to float
        precipitation = float(precipitation_str)
        wind = float(wind_str)
        temp_max = float(temp_max_str)
        temp_min = float(temp_min_str)

        # validation: check for negative numbers
        if any(val < 0 for val in [precipitation, wind]):
            raise ValueError("Invalid input values. Please enter positive numbers only.")

        # validation: check if Min Temp is numeric (including negative values)
        if not all(re.match(r'^-?\d+\.?\d*$', value) for value in [temp_min_str, temp_max_str]):
            raise ValueError("Invalid input values. Please enter valid numbers.")

        # make a prediction using the trained model
        input_data = pd.DataFrame([[precipitation, wind, temp_max, temp_min]],
                                  columns=['precipitation', 'wind', 'temp_max', 'temp_min'])

        # predict the weather using the trained model
        weather_prediction_encoded = model.predict(input_data)

        # extract the specific prediction from the array
        predicted_weather_encoded = weather_prediction_encoded[0]

        # inverse transform to get the original categorical value
        predicted_weather = weather_encoded.columns[predicted_weather_encoded.argmax()]

        # display the prediction
        lab_ans.config(text=f"Predicted Weather Type: {predicted_weather}")

        # clear input fields
        ent_precipitation.delete(0, 'end')
        ent_wind.delete(0, 'end')
        ent_temp_max.delete(0, 'end')
        ent_temp_min.delete(0, 'end')

        # set focus on the first input field
        ent_precipitation.focus_set()

    except ValueError as e:
        messagebox.showerror("Error", str(e))

        # clear input fields
        ent_precipitation.delete(0, 'end')
        ent_wind.delete(0, 'end')
        ent_temp_max.delete(0, 'end')
        ent_temp_min.delete(0, 'end')

        # set focus on the first input field
        ent_precipitation.focus_set()
        # clear output field
        lab_ans.config(text="")

btn_predict = Button(root, text="Predict Weather", font=f1, command=find)
lab_ans = Label(root, font=f2, fg="darkblue")
btn_predict.place(x=700, y=510)
lab_ans.place(x=700, y=592)

root.mainloop()

