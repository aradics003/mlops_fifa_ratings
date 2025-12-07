import streamlit as st
from evidently.metrics import *
from evidently.tests import *
import pandas as pd

st.set_page_config(
    page_title="FIFA23 dataset and data drift report",
    layout="wide",
    initial_sidebar_state="collapsed"
)
st.sidebar.title("Home Page")
st.markdown("# Inference dataset and data drift report")
st.sidebar.markdown("# Reports")

browse_test_file = st.container()
show_imported_dataset = st.container()
evidently = st.container()
live_streaming = st.container()

def get_raw_data():
    df_train = pd.read_csv('FIFA23_official_data_80.csv')
    df_test = pd.read_csv('FIFA23_official_data_20.csv')
    #experiment_name = '1'
    
    return df_train, df_test

df_train, df_test = get_raw_data()

st.session_state["df_train"] = df_train

with browse_test_file:
    uploaded_file = st.file_uploader("Please browse a test dataset for inference")
    
    if uploaded_file is not None:
        
        # Can be used wherever a "file-like" object is accepted:
        imported_test_df = pd.read_csv(uploaded_file)
        st.session_state["imported_test_df"] = imported_test_df
        #st.write(imported_test_df.head(20))


if uploaded_file is not None:
    with show_imported_dataset:
        st.header("FIFA23 test dataset sample")

        st.write(imported_test_df.head(20))
       
    # Live streaming
    import time
    #!/usr/bin/env python
    import psutil
    
    index = 0
    cpu_load = []
    with live_streaming:
        st.header("Streaming plot 'CPU load'")

        # gives a single float value
        cpu_load.append(psutil.cpu_percent())
        # gives an object with many fields
        chart = st.empty()
        chart.line_chart(pd.Series(cpu_load))

        while True:
            cpu_load.append(psutil.cpu_percent())
            if len(pd.Series(cpu_load)) > 20:
                cpu_list = pd.Series(cpu_load).iloc[index-20:index]
            else:
                cpu_list = pd.Series(cpu_load)

            # Clear all those elements:
            chart.empty()
            chart.line_chart(cpu_list)
            
            index += 1
            time.sleep(1)
 