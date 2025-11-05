
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder,OneHotEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
import streamlit as st

lb=LabelEncoder()

def detect_outlier(df,column_name):
    q1 = df[column_name].quantile(0.25)
    q3 = df[column_name].quantile(0.75)
    iqr =  q3 - q1

    lower_bound= q1 - 1.5*(iqr)
    upper_bound  = q3 + 1.5 *(iqr)
    
    return lower_bound,upper_bound,df[(df[column_name]>upper_bound)]


def height_predictor():
    df=pd.read_csv("height_data.csv")
    df["gender"]=lb.fit_transform(df["gender"])
    x=df[["age","weight","gender"]]
    y=df[["height"]]

    lr=LinearRegression()
    x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=10)
    lr.fit(x_train,y_train)
    print(lr.predict(x_test))
    print(y_test)

    return lr

def model():


    df = pd.read_csv("healthinsurance.csv")
    # df.drop(columns=["no_of_dependents"],inplace=True)
    df.dropna(inplace=True)
    
    df.drop(index=df[df["bmi"]=="[24.07581439]"].index,inplace=True)
    df.drop(index=df[df["regular_ex"]=="No"].index,inplace=True)
    
    df["bmi"]=df["bmi"].astype(float)

    df["bmi"].fillna(df["bmi"].mean(),inplace=True)
    df["age"].fillna(df["age"].mean(),inplace=True)

    categories = []
    for value in df["bmi"]:
        if value<18.5:
            categories.append("underweight")
        elif value>18.5 and value<24.9:
            categories.append("normal")
        elif value>25 and value<29.9:
            categories.append("overweight")
        else:
            categories.append("obese")


    df["bmi_category"] = categories

    l,u,out = detect_outlier(df,"bmi")

    new_df = df[df["bmi"]<u]


    X=new_df.drop(columns=["claim","bmi_category"],axis=1)
    y=new_df[["claim"]]


    tr=ColumnTransformer(
        [
        ("encode_sex",OneHotEncoder(sparse_output=False),["sex"]),
        ("encode_hered",OneHotEncoder(sparse_output=False),["hereditary_diseases"]),
        ("encode_city",OneHotEncoder(sparse_output=False),["city"]),
        ("encode_job_title",OneHotEncoder(sparse_output=False),["job_title"]),
        # ("encode_bmi_category",OneHotEncoder(sparse_output=False),["bmi_category"])
        ],
        remainder="passthrough"
    )
    X_arr = tr.fit_transform(X)
    X_df  = pd.DataFrame(X_arr,columns=tr.get_feature_names_out())

    X_train,X_test,y_train,y_test= train_test_split(X_df,y,test_size=0.2,random_state=42)

    return new_df,X_train,X_test,y_train,y_test,tr