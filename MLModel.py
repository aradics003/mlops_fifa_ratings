import pickle
import pandas as pd
from flask import jsonify
from constants import NOMINAL_COLUMNS, DISCRETE_COLUMNS, CONTINOUS_COLUMNS
import numpy as np
import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path
from xgboost import XGBRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
import numpy as np
import json
import os
import mlflow
from mlflow.artifacts import download_artifacts

class MLModel:
    def __init__(self, client):

        self.client = client
        self.model = None
        self.fill_values_nominal = None
        self.fill_values_discrete = None
        self.fill_values_continuous = None
        self.min_max_scaler_dict = None
        self.onehot_encoders = None
        self.load_staging_model()

        '''self.fill_values_nominal = (MLModel.load_model(
            'artifacts/nan_outlier_handler/fill_values_nominal.pkl') 
                if os.path.exists('artifacts/nan_outlier_handler/fill_values_nominal.pkl') 
                else print('fill_values_nominal.pkl does not exist'))
        self.fill_values_discrete = (MLModel.load_model(
            'artifacts/nan_outlier_handler/fill_values_discrete.pkl') 
                if os.path.exists('artifacts/nan_outlier_handler/fill_values_discrete.pkl') 
                else print('fill_values_discrete.pkl does not exist'))
        self.fill_values_continuous = (MLModel.load_model(
            'artifacts/nan_outlier_handler/fill_values_continuous.pkl') 
                if os.path.exists('artifacts/nan_outlier_handler/fill_values_continuous.pkl') 
                else print('fill_values_continuous.pkl does not exist'))
        self.min_max_scaler_dict = (MLModel.load_model(
            'artifacts/encoders/min_max_scaler_dict.pkl') 
                if os.path.exists('artifacts/encoders/min_max_scaler_dict.pkl') 
                else print('min_max_scaler_dict.pkl does not exist'))
        self.onehot_encoders = (MLModel.load_model(
            'artifacts/encoders/onehot_encoders_dict.pkl') 
                if os.path.exists('artifacts/encoders/onehot_encoders_dict.pkl') 
                else print('onehot_encoders_dict.pkl does not exist'))
        self.model = (MLModel.load_model(
            'artifacts/models/xgb_model.pkl') 
                if os.path.exists('artifacts/models/xgb_model.pkl') 
                else print('xgb_model.pkl does not exist'))
    '''
    def load_staging_model(self):
        """
        Load the latest model tagged with 'Staging' stage from MLflow 
        if available.
        
        If a model with the 'Staging' tag exists, it loads the model 
        and associated artifacts. Otherwise, prints a warning.

        Returns:
            None
        """
        try:
            latest_staging_model = None
            for model in self.client.search_registered_models():
                for latest_version in model.latest_versions:
                    if latest_version.current_stage == "Staging":
                        latest_staging_model = latest_version
                        break
                if latest_staging_model:
                    break
            
            if latest_staging_model:
                model_uri = latest_staging_model.source
                self.model = mlflow.sklearn.load_model(model_uri)
                print("Staging model loaded successfully.")
                
                # Load associated artifacts
                artifact_uri = latest_staging_model.source.rpartition('/')[0]
                self.load_artifacts(artifact_uri)
            else:
                print("No staging model found.")
                
        except Exception as e:
            print(f"Error loading model or artifacts: {e}")

    def load_artifacts(self, artifact_uri):
        """
        Load necessary artifacts (e.g., scalers, encoders) from the given 
        artifact URI.

        Parameters:
            artifact_uri (str): The URI of the artifact directory containing 
            necessary files.

        Returns:
            None
        """
        try:
            # Load nominal fill values
            nominal_path = download_artifacts(artifact_uri=f"""
                    {artifact_uri}/fill_values_nominal.json""")
            with open(nominal_path, 'r') as f:
                self.fill_values_nominal = json.load(f)

            # Load discrete fill values
            discrete_path = download_artifacts(artifact_uri=f"""
                    {artifact_uri}/fill_values_discrete.json""")
            with open(discrete_path, 'r') as f:
                self.fill_values_discrete = json.load(f)

            # Load continuous fill values
            continuous_path = download_artifacts(artifact_uri=f"""
                    {artifact_uri}/fill_values_continuous.json""")
            with open(continuous_path, 'r') as f:
                self.fill_values_continuous = json.load(f)

            # Load MinMaxScaler dictionary
            scaler_path = download_artifacts(artifact_uri=f"""
                    {artifact_uri}/min_max_scaler_dict.pkl""")
            with open(scaler_path, 'rb') as f:
                self.min_max_scaler_dict = pickle.load(f)

            # Load OneHotEncoders
            encoders_path = download_artifacts(artifact_uri=f"""
                    {artifact_uri}/onehot_encoders.pkl""")
            with open(encoders_path, 'rb') as f:
                self.onehot_encoders = pickle.load(f)

            print("Artifacts loaded successfully.")

        except Exception as e:
            print(f"Error loading artifacts: {e}")

    def reset(self, a=None):
        self.fill_values_nominal = (MLModel.load_model(
            'artifacts/nan_outlier_handler/fill_values_nominal.pkl') 
                if os.path.exists('artifacts/nan_outlier_handler/fill_values_nominal.pkl') 
                else print('fill_values_nominal.pkl does not exist'))
        self.fill_values_discrete = (MLModel.load_model(
            'artifacts/nan_outlier_handler/fill_values_discrete.pkl') 
                if os.path.exists('artifacts/nan_outlier_handler/fill_values_discrete.pkl') 
                else print('fill_values_discrete.pkl does not exist'))
        self.fill_values_continuous = (MLModel.load_model(
            'artifacts/nan_outlier_handler/fill_values_continuous.pkl') 
                if os.path.exists('artifacts/nan_outlier_handler/fill_values_continuous.pkl') 
                else print('fill_values_continuous.pkl does not exist'))
        self.min_max_scaler_dict = (MLModel.load_model(
            'artifacts/encoders/min_max_scaler_dict.pkl') 
                if os.path.exists('artifacts/encoders/min_max_scaler_dict.pkl') 
                else print('min_max_scaler_dict.pkl does not exist'))
        self.onehot_encoders = (MLModel.load_model(
            'artifacts/encoders/onehot_encoders_dict.pkl') 
                if os.path.exists('artifacts/encoders/onehot_encoders_dict.pkl') 
                else print('onehot_encoders_dict.pkl does not exist'))
        self.model = (MLModel.load_model(
            'artifacts/models/xgb_model.pkl') 
                if os.path.exists('artifacts/models/xgb_model.pkl') 
                else print('xgb_model.pkl does not exist'))
        self.cache.clear()


    def preprocessing_pipeline(self, df):
        """Preprocess the data to handle missing values,
        create new features, encode categorical features, 
        and normalize the data using min max scaling.
        Returns the preprocessed dataframe.
        
        Keyword arguments:
        df -- DataFrame with the data

        Returns:
        df -- DataFrame with the preprocessed data
        """

        folder = 'artifacts/encoders'
        MLModel.create_new_folder(folder)

        folder = 'artifacts/preprocessed_data'
        MLModel.create_new_folder(folder)

        folder = 'artifacts/models'
        MLModel.create_new_folder(folder)

        folder = 'artifacts/nan_outlier_handler'
        MLModel.create_new_folder(folder)
        

        df = df.drop(columns = ["ID", "Name", "Photo", "Nationality", "Flag", "Club",
                        "Club Logo", "Special", "Real Face", "Joined",
                        "Kit Number",
                        "Best Overall Rating" # too few values
                        ])

        df['Preferred Foot'] = df['Preferred Foot'].map({'Left': True, 'Right': False}) #The logic is that lef-footed players are more rare

        df['Work Rate 1'] = df['Work Rate'].str.split('/', expand=True)[0].str.strip()
        df['Work Rate 2'] = df['Work Rate'].str.split('/', expand=True)[1].str.strip()

        mapping = {'Low': 0, 'Medium': 1, 'High': 2}
        df['Work Rate 1'] = df['Work Rate 1'].map(mapping)
        df['Work Rate 2'] = df['Work Rate 2'].map(mapping)

        df['Work Rate 1'] = df['Work Rate 1'].replace('N/A', np.nan)
        df['Work Rate 2'] = df['Work Rate 2'].replace('N/A', np.nan)
        df = df.drop(columns = ["Work Rate"])

        df["Height"] = df["Height"].str.replace("cm", "")
        df["Weight"] = df["Weight"].str.replace("kg", "")
        df["Release Clause"] = df["Release Clause"].apply(MLModel.money_to_number)
        df["Value"] = df["Value"].apply(MLModel.money_to_number)
        df["Wage"] = df["Wage"].apply(MLModel.money_to_number)
        df['Loaned From'] = df['Loaned From'].notna()
        df['Position'] = df['Position'].str.replace(r'<span[^>]*>', '', regex=True)

        df['Contract Valid Until'] = df['Contract Valid Until'].apply(MLModel.to_days_until)
        df.rename(columns={'Preferred Foot': 'Left-footed'}, inplace=True)

        df['Age_Squared'] = df['Age'] * df['Age']

        for col in CONTINOUS_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        self.fill_values_nominal = {col: df[col].mode()[0] for col in NOMINAL_COLUMNS}
        self.fill_values_discrete = {col: df[col].median() for col in DISCRETE_COLUMNS}
        self.fill_values_continuous = {col: df[col].mean(skipna=True) for col in CONTINOUS_COLUMNS}

        for col in NOMINAL_COLUMNS:
            df[col] = df[col].fillna(self.fill_values_nominal[col])

        for col in DISCRETE_COLUMNS:
            df[col] = df[col].fillna(self.fill_values_discrete[col])

        for col in CONTINOUS_COLUMNS:
            df[col] = df[col].fillna(self.fill_values_continuous[col])

        for col in CONTINOUS_COLUMNS:
            df[col + '_zscore'] = stats.zscore(df[col])
            outlier_indices = df[abs(df[col + '_zscore']) > 3].index
            df[col] = df[col].astype(float)
            df.loc[outlier_indices, col] = df[col].mean()

            # Drop the Z-score column as it's no longer needed
            df.drop(columns=[col + '_zscore'], inplace=True)

        # OneHot Encoding for ML
        self.onehot_encoders = {}

        for col in NOMINAL_COLUMNS:
            encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')

            # print("Type of OH encoder: ", type(encoder))
            new_data = encoder.fit_transform(df[col].to_numpy().reshape(-1, 1))

            new_df = pd.DataFrame(new_data, columns=encoder.get_feature_names_out([col]))
            df = pd.concat([df, new_df], axis=1)

            self.onehot_encoders[col] = encoder

        df.drop(columns=NOMINAL_COLUMNS, inplace=True)

        self.min_max_scaler_dict = {}
        
        for col in df.columns:
            min_max_scaler = MinMaxScaler()
            df[col] = min_max_scaler.fit_transform(df[[col]])
            self.min_max_scaler_dict[col] = min_max_scaler

        mlflow.log_dict(self.fill_values_nominal, 
                        "fill_values_nominal.json")
        mlflow.log_dict(self.fill_values_discrete, 
                        "fill_values_discrete.json")
        mlflow.log_dict(self.fill_values_continuous, 
                        "fill_values_continuous.json")
        
        # Serialize and log scalers and encoders
        with open("min_max_scaler_dict.pkl", "wb") as f:
            pickle.dump(self.min_max_scaler_dict, f)
        mlflow.log_artifact("min_max_scaler_dict.pkl")

        with open("onehot_encoders.pkl", "wb") as f:
            pickle.dump(self.onehot_encoders, f)
        mlflow.log_artifact("onehot_encoders.pkl")

        '''MLModel.save_model(fill_values_nominal, 
                           'artifacts/nan_outlier_handler/fill_values_nominal.pkl')
        MLModel.save_model(fill_values_discrete, 
                           'artifacts/nan_outlier_handler/fill_values_discrete.pkl')
        MLModel.save_model(fill_values_continuous, 
                           'artifacts/nan_outlier_handler/fill_values_continuous.pkl')
        MLModel.save_model(min_max_scaler_dict, 
                           'artifacts/encoders/min_max_scaler_dict.pkl')
        MLModel.save_model(onehot_encoders, 
                           'artifacts/encoders/onehot_encoders_dict.pkl')'''

        return df

    def preprocessing_pipeline_inference(self, sample_data):
        """Preprocess the inference row to match
        the features we created for training data.
        Returns the preprocessed dataframe for inference.
        
        Keyword arguments:
        sample_data -- Pandas series with the inference data

        Returns:
        input_df -- DataFrame with the preprocessed inference data
        """
        
        sample_data = pd.DataFrame(sample_data)

        

        sample_data = sample_data.drop(columns = ["ID", "Name", "Photo", "Nationality", "Flag", "Club",
                        "Club Logo", "Special", "Real Face", "Joined",
                        "Kit Number",
                        "Best Overall Rating" # too few values
                        ])

        sample_data['Preferred Foot'] = sample_data['Preferred Foot'].map({'Left': True, 'Right': False}) #The logic is that lef-footed players are more rare

        sample_data['Work Rate 1'] = sample_data['Work Rate'].str.split('/', expand=True)[0].str.strip()
        sample_data['Work Rate 2'] = sample_data['Work Rate'].str.split('/', expand=True)[1].str.strip()

        mapping = {'Low': 0, 'Medium': 1, 'High': 2}
        sample_data['Work Rate 1'] = sample_data['Work Rate 1'].map(mapping)
        sample_data['Work Rate 2'] = sample_data['Work Rate 2'].map(mapping)

        sample_data['Work Rate 1'] = sample_data['Work Rate 1'].replace('N/A', np.nan)
        sample_data['Work Rate 2'] = sample_data['Work Rate 2'].replace('N/A', np.nan)
        sample_data = sample_data.drop(columns = ["Work Rate"])

        

        sample_data["Height"] = sample_data["Height"].str.replace("cm", "")
        sample_data["Weight"] = sample_data["Weight"].str.replace("kg", "")
        sample_data["Release Clause"] = sample_data["Release Clause"].apply(MLModel.money_to_number)
        sample_data["Value"] = sample_data["Value"].apply(MLModel.money_to_number)
        sample_data["Wage"] = sample_data["Wage"].apply(MLModel.money_to_number)
        sample_data['Loaned From'] = sample_data['Loaned From'].notna()
        sample_data['Position'] = sample_data['Position'].str.replace(r'<span[^>]*>', '', regex=True)

        sample_data['Contract Valid Until'] = sample_data['Contract Valid Until'].apply(MLModel.to_days_until)
        sample_data.rename(columns={'Preferred Foot': 'Left-footed'}, inplace=True)

        sample_data['Age_Squared'] = sample_data['Age'] * sample_data['Age']

        for col in CONTINOUS_COLUMNS:  
            sample_data[col] = pd.to_numeric(sample_data[col], errors='coerce')

        for col in NOMINAL_COLUMNS:
            sample_data[col] = sample_data[col].astype(type(self.fill_values_nominal[col]))
            sample_data[col] = sample_data[col].fillna(self.fill_values_nominal[col])
        
        for col in DISCRETE_COLUMNS:
            sample_data[col] = sample_data[col].astype(type(self.fill_values_discrete[col]))
            sample_data[col] = sample_data[col].fillna(self.fill_values_discrete[col])
        
        for col in CONTINOUS_COLUMNS:
            sample_data[col] = sample_data[col].astype(float) 
            sample_data[col] = sample_data[col].fillna(self.fill_values_continuous[col])
        
        for col, encoder in self.onehot_encoders.items():
            new_data = encoder.transform(sample_data[col].to_numpy().reshape(-1, 1))
            new_df = pd.DataFrame(new_data, columns=encoder.get_feature_names_out([col]))
            sample_data = pd.concat([sample_data, new_df], axis=1).drop(columns=[col])
        for col, scaler in self.min_max_scaler_dict.items():
            if col in sample_data.columns:
                sample_data[col] = scaler.transform(sample_data[[col]])
        if 'Overall' in sample_data.columns:
            sample_data = sample_data.drop(columns=['Overall'])
        
        return sample_data

    def get_r2(self, X_train, X_test, y_train, y_test):
        """
        Calculate and print the accuracy of the model on both the training and test data sets.
        
        Args:
            X_train: Features for the training set.
            X_test: Features for the test set.
            y_train: Actual labels for the training set.
            y_test: Actual labels for the test set.

        Returns:
            A tuple containing the training accuracy and the test accuracy.
        """
        y_train_pred = self.model.predict(X_train)

        y_test_pred = self.model.predict(X_test)

        train_r2 = r2_score(y_train, y_train_pred)
        test_r2 = r2_score(y_test, y_test_pred)

        return train_r2, test_r2

    def train_and_save_model(self, df):
        """Train the model and save it to a file. 
        Returns the train and test accuracy.
        
        Keyword arguments:
        df -- DataFrame with the preprocessed data

        Returns:
        train_accuracy -- Accuracy of the model on the training set
        test_accuracy -- Accuracy of the model on the test set
        """

        y = df["Overall"]
        X = df.drop(columns="Overall")

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.10, random_state=42)

        xgb = XGBRegressor(max_depth=4, n_estimators=10)
        xgb.fit(X_train, y_train)

        self.model = xgb

        train_r2, test_r2 = self.get_r2(X_train, X_test, y_train, y_test)

        return train_r2, test_r2, xgb
    
    def predict(self, inference_row):
        """
        Make a prediction using the preloaded staging model.

        Parameters:
            inference_row (list): A list of values representing a 
            single row of data for prediction.

        Returns:
            int: Predicted class label.
        """
        if self.model is None:
            return {'error': 'No staging model is loaded'}, 400

        processed_data = self.preprocessing_pipeline_inference(inference_row)
        prediction = self.model.predict(processed_data)
        y_pred = self.min_max_scaler_dict['Overall'].inverse_transform(prediction.reshape(-1,1)) #transforming back from min-max scale
        return y_pred

    @staticmethod
    def create_new_folder(folder):
        """Create a new folder if it doesn't exist.
        
        Keyword arguments:
        folder -- Path to the folder

        Returns:
        None
        """
        Path(folder).mkdir(parents=True, exist_ok=True)

    @staticmethod
    def save_model(model, file_path):
        with open(file_path, 'wb') as file:
            pickle.dump(model, file)

    @staticmethod
    def load_model(file_path):
        with open(file_path, 'rb') as file:
            model = pickle.load(file)
        return model
    
    @staticmethod
    def money_to_number(value):
        if isinstance(value, str):
            value = value.replace("M", "000000")
            value = value.replace("K", "000")
            value = value.replace('.', '')
            value = value.replace('€', '')
            return value
        return value  # in case of NaN or None

    @staticmethod
    def to_days_until(val):
        ref_date = pd.Timestamp('2022-09-01')
        if pd.isna(val):
            return 0.0
        try:
            # If it's a plain year (like '2025'), assume June 30 of that year
            if val.strip().isdigit():
                dt = pd.Timestamp(f"{val}-06-30")
            else:
                dt = pd.to_datetime(val, errors='coerce')
            if pd.isna(dt) or dt < ref_date:
                return 0.0
            # Compute days until contract end
            return (dt - ref_date).days
        except Exception:
            return 0.0
    
    ''' @staticmethod    
        def create_new_features(df, col_name):
            """Create new features based on the description in hourse-colic.names.original
            
            Keyword arguments:
            df -- DataFrame with the data
            col_name -- name of the column to be modified

            Returns:
                df -- DataFrame with the new features
            """
            modified_col_name = f"{col_name}_modified"
            df[modified_col_name] = df[col_name].apply(lambda x: str(x)
                                                if pd.notna(x) and len(str(x)) > 3
                                                else None)

            # Create new features based on the description in hourse-colic.names.original
            df[f"{col_name}_lesion_site"] = df[modified_col_name].apply(lambda x: int(x[:2])
                                                        if x and x[:2] in ['00', '11']
                                                        else int(x[0])
                                                        if x else None)
            df[f"{col_name}_type"] = df[modified_col_name].apply(lambda x: int(x[2])
                                                    if x and x[:2] in ['00', '11']
                                                    else int(x[1])
                                                    if x else None)
            df[f"{col_name}_subtype"] = df[modified_col_name].apply(lambda x: int(x[3])
                                                        if x and x[:2] in ['00', '11']
                                                    else int(x[2])
                                                    if x else None)
            df[f"{col_name}_specific_code"] = df[modified_col_name].apply(lambda x: int(x[4:])
                                                            if x and len(x) > 4 and x[3:] != '10'
                                                            else int(x[3:])
                                                            if x and len(x) > 3
                                                            else None)

            df = df.drop(columns=[modified_col_name])
            return df'''
        