from model import *


def current_data_by_user():
    df,X_train,X_test,y_train,y_test,tr = model()

    rfr= RandomForestRegressor()
    rfr.fit(X_train,y_train["claim"])
    select=st.sidebar.selectbox("Select Index for Prediction:",options=X_test.index.tolist())
    st.write(select)
    st.write(f"Age: {df.loc[select,'age']}")




