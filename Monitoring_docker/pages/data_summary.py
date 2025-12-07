import streamlit as st
import streamlit.components.v1 as components
from evidently import Report
from evidently.presets import DataSummaryPreset
from evidently.metrics import *
from evidently.tests import *
import pandas as pd

evidently = st.container()
df_train = st.session_state.get("df_train", None)
imported_test_df = st.session_state.get("imported_test_df", None)

if imported_test_df is not None:
    with evidently:
        st.header("Data summary report")

        reference = df_train.copy()
        current = imported_test_df.copy()

        report = Report(metrics=[
        DataSummaryPreset(),
            ],
            include_tests=True)

        snapshot = report.run(reference_data=reference, current_data=current)

        snapshot.save_html('summary.html')

        HtmlFile = open("summary.html", 'r', encoding='utf-8')
        source_code = HtmlFile.read() 
        #print(source_code)
        components.html(source_code, height=2000, scrolling=True)
       