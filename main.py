import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder,OneHotEncoder
from sklearn.metrics import r2_score, accuracy_score,mean_absolute_error
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
import streamlit as st
from current_data import current_data_by_user
from model import model,height_predictor

def current_data_load(func):
    func()



# load data and train model
df,X_train,X_test,y_train,y_test,tr = model()

linear_model= LinearRegression()

linear_model.fit(X_train,y_train)

# st.write(y_test.iloc[2,:])
st.set_page_config(layout="wide")

# st.write(linear_model.predict([X_test.iloc[2,:]]))

y_predict = linear_model.predict(X_test)

# st.write(r2_score(y_test,y_predict))


rfr = RandomForestRegressor()

selected = st.sidebar.selectbox("Select:",options=["Predict Claim Amount by Changing","Add New User Data","Predict New User Data","Data Preview"],index=0)

st.title("🧑‍⚕️Insurance Claim Amount Prediction")

def predict_bmi_category():
    lg=LogisticRegression()
    x=df[["bmi"]]
    y=df[["bmi_category"]]
    lg.fit(x,y)

    return lg

height_pred=height_predictor()
if selected=="Predict Claim Amount by Changing":    
    age=st.number_input("Age:",max_value=100,value=int(X_test.loc[X_test.index[0],"remainder__age"]),key="age")
    gender=st.selectbox("Select Gender:",options=["male","female"],index=0)
    weight=st.number_input("Weight:",max_value=100,value=int(X_test.loc[X_test.index[0],"remainder__weight"]),key="weight")
    bmi=weight/(height_pred.predict([[age,weight,1 if gender=="male" else 0]])[0]/100)**2
    st.selectbox("BMI: ",options=[round(bmi[0],2)],index=0)
    hereditary_diseases=st.selectbox("Hereditry Diseases:",options=df["hereditary_diseases"].unique(),index=0)
    job_title=st.selectbox("Job Title:",options=df["job_title"].unique(),index=0)
    city=st.selectbox("City:",options=df["city"].unique(),index=0)
    blood_pressure=st.number_input("Blood Pressure:",max_value=200,value=int(X_test.loc[X_test.index[0],"remainder__bloodpressure"]),key="blood_pressure")
    smoking=st.selectbox("Smoking:",options=["No","Yes"],index=0,key="smoking")
    diabetes=st.selectbox("Diabetes:",options=["No","Yes"],index=0,key="diabetes")
    regular_exercise=st.selectbox("Regular Exercise:",options=["No","Yes"],index=0,key="regular_exercise")




    

    btn=st.button("Predict Claim Amount")
    if btn:
        lg=predict_bmi_category()
        # bmi=weight/(height_pred.predict([[age,weight,1 if gender=="male" else 0]])[0]/100)**2
        st.sidebar.write(f"BMI Category: {lg.predict([bmi])[0]}")
        rfr.fit(X_train,y_train["claim"])

        input_data = pd.DataFrame(
            {
                "age":age,
                "sex":gender,
                "weight":weight,
                "hereditary_diseases":hereditary_diseases,
                "job_title":job_title,
                "city":city,
                "bmi":bmi,
                "bloodpressure":blood_pressure,     
                "smoker":1 if smoking=="Yes" else 0,
                "diabetes":1 if diabetes=="Yes" else 0,
                "regular_ex":1 if regular_exercise=="Yes" else 0
            },index=[0]
        )

        input_arr = tr.transform(input_data)
        input_df = pd.DataFrame(input_arr,columns=tr.get_feature_names_out())
        prediction = rfr.predict(input_df)
        st.sidebar.write(f"Model Evalutation: {r2_score(y_test,rfr.predict(X_test))*100:.4f}")
        st.sidebar.write(f"MSE:{mean_absolute_error(y_test,rfr.predict(X_test)):.2f}")
        st.sidebar.write(f"Predicted Claim Amount: ₹{prediction[0]:.2f}")

elif selected=="Add New User Data":
    st.subheader("Add New User Data")
    new_age=st.number_input("Age:",max_value=100,value=25,key="new_age")
    new_gender=st.selectbox("Select Gender:",options=["male","female"],index=0,key="new")
    new_weight=st.number_input("Weight:",max_value=100,value=70,key="new_weight")
    new_title=st.text_input("Job Title:",value="Engineer",key="new_job")
    # new_bmi=st.number_input("BMI: ",value=30,key="bmi")
    new_hereditary_diseases=st.selectbox("Hereditry Diseases:",options=df["hereditary_diseases"].unique(),index=0,key="new_her ed")
    new_city=st.text_input("City:",value="Rajasthan",key="new_city")
    new_blood_pressure=st.number_input("Blood Pressure:",max_value=200,value=120,key="new_blood_pressure")
    new_smoking=st.selectbox("Smoking:",options=["No","Yes"],index=0,key="new_smoking")
    new_diabetes=st.selectbox("Diabetes:",options=["No","Yes"],index=0,key="new_diabetes")
    new_regular_exercise=st.selectbox("Regular Exercise:",options=["No","Yes"],index=0,key="new_regular_exercise")     
    new_claim=st.number_input("Claim Amount:",max_value=100000,value=5000,key="new_claim")

    add_btn=st.button("Add New User Data")


    if add_btn:
        lg=predict_bmi_category()
        new_bmi=new_weight/(height_pred.predict([[new_age,new_weight,1 if new_gender=="male" else 0]])[0]/100)**2
        new_bmi_category=lg.predict([new_bmi])

        st.spinner("Starts..")
        # st.write(f"BMI Category:- {new_bmi_category} BMI Value: {new_bmi}")

        new_data = pd.DataFrame(
            {
                "age":[new_age],          
                "sex":[new_gender]          
                ,"weight":[new_weight],
                "bmi":[round(new_bmi[0],2)],              
                "hereditary_diseases":[new_hereditary_diseases],
                "job_title":[new_title],
                "city":[new_city],
                "bloodpressure":[new_blood_pressure],     
                "smoker":[1 if new_smoking=="Yes" else 0],
                "diabetes":[1 if new_diabetes=="Yes" else 0],
                "regular_ex":[1 if new_regular_exercise==1 else 0], 
                "bmi_category":[new_bmi_category[0]],
                "claim":[new_claim]
            },
        )
      
        dd=pd.read_csv("new_data_health_insurance.csv")
        dd=pd.concat([dd,new_data],ignore_index=True)
        dd.to_csv("new_data_health_insurance.csv",index=False)
        df=pd.concat([df,new_data],ignore_index=False)
        df.to_csv("healthinsurance.csv",index=False)
        st.success("New user data added successfully!")    


elif selected=="Predict New User Data":
    st.subheader("Predict Claim Amount for New User Data")
    new_data = pd.read_csv("new_data_health_insurance.csv")
    new_data.drop_duplicates(inplace=True)
    st.write(new_data)
    btn=st.button("Predict Claim Amount for New Data")
    select = st.sidebar.selectbox("Select:",options=["City-Wise Prediction","All"],index=0)
    if select=="City-Wise Prediction":           
        city=st.selectbox("City:",options=new_data["city"].unique(),index=0,key="new_data_city")   
        data=(new_data[new_data["city"]==city])

        new_X=data.drop(columns=["claim","bmi_category"],axis=1)
    else:
        new_X=new_data.drop(columns=["claim","bmi_category"],axis=1)

    if btn:
        rfr.fit(X_train,y_train["claim"])
        new_X_arr = tr.transform(new_X)
        new_X_df  = pd.DataFrame(new_X_arr,columns=tr.get_feature_names_out())
        new_predictions = rfr.predict(new_X_df)
        # new_data["Predicted_Claim_Amount"] = new_predictions
        # st.write(new_data[new_data["city"]==city])
        st.write(new_predictions)
elif selected=="Data Preview":
    city=st.sidebar.selectbox("Select City: ",options=df["city"].unique(),index=0)
    job_title=st.sidebar.selectbox("Select Job Title: ",options=df["job_title"].unique(),index=0)
    gender=st.sidebar.selectbox("Select Gender: ",options=df["sex"].unique(),index=0)

    st.write(df[((df["city"]==city) & (df["job_title"]==job_title)) & (df["sex"]==gender)])

# st.write(rfr.predict([X_test.iloc[10,:]]))


# st.write(r2_score(y_test,rfr.predict(X_test)))


