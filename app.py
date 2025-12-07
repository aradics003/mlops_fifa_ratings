from flask import Flask, request
from flask_restx import Api, Resource, fields
from werkzeug.datastructures import FileStorage
import os
import pandas as pd
from MLModel import MLModel
import mlflow
from mlflow import MlflowClient
from datetime import datetime
from mlflow.exceptions import MlflowException

# Set MLflow tracking URI
mlflow.set_tracking_uri("http://127.0.0.1:5102")

# Set default experiment
experiment_name = "default_experiment"
if not mlflow.get_experiment_by_name(experiment_name):
    mlflow.create_experiment(experiment_name)
mlflow.set_experiment(experiment_name)

app = Flask(__name__)
api = Api(app, version='1.0', title='API Documentation')

client = MlflowClient()
try:
    obj_mlmodel = MLModel(client = client)
    if obj_mlmodel.model is None:
        print("""⚠️  Warning: No 'Staging' model found. 
              Training is still possible.""")
except Exception as e:
    print(f"""⚠️  Warning: Could not load 'Staging' model. 
          Training is still possible. Error: {e}""")
    obj_mlmodel = MLModel(client=client)



predict_model = api.model('PredictModel', {
    'inference_row': fields.List(fields.Raw, required=True, 
                                 description='A row of data for inference')
})

file_upload = api.parser()
file_upload.add_argument('file', location='files',
                         type=FileStorage, required=True,
                         help='CSV file for training')

ns = api.namespace('model', description='Model operations')

@ns.route('/train')
class Train(Resource):
    @ns.expect(file_upload)
    def post(self):
        args = file_upload.parse_args()
        uploaded_file = args['file']
        if os.path.splitext(uploaded_file.filename)[1] != '.csv':
            return {'error': 'Invalid file type'}, 400
        
        data_path = "FIFA_23_official_data.csv"
        uploaded_file.save(data_path)
        
        try:
            run_name = f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            model_name = "FIFA Rating model"

            with mlflow.start_run(run_name=run_name) as run:
                df = pd.read_csv(data_path)
                #input_example = df.drop(columns="Overall").iloc[:1] 
                infer_df = df.astype({col: "float64" for col in df.select_dtypes("int").columns})
                signature = mlflow.models.infer_signature(infer_df.drop(columns="Overall"), infer_df["Overall"])
                df = obj_mlmodel.preprocessing_pipeline(df)
                df.to_csv("evidently_data.csv", index=False)
                mlflow.log_artifact(data_path, artifact_path="datasets")

                train_r2, test_r2, xgb = obj_mlmodel.train_and_save_model(df)
                mlflow.log_metric("train_r2", train_r2)
                mlflow.log_metric("test_r2", test_r2)

                mlflow.sklearn.log_model(
                    sk_model=xgb,
                    name="model",
                    #input_example=input_example,
                    signature=signature
                )

                model_uri = f"runs:/{run.info.run_id}/model"
                registered_model_version = mlflow.register_model(model_uri=model_uri, name=model_name)

                mlflow_client = mlflow.tracking.MlflowClient()
                #mlflow_client.transition_model_version_stage(name=model_name,version=registered_model_version.version,stage= "Staging")
                mlflow_client.set_registered_model_alias(
                    name="FIFA Rating model",
                    alias="staging",
                    version=1
                )
                '''obj_mlmodel.save_model(xgb, 'artifacts/models/xgb_model.pkl')
                df.to_csv('artifacts/preprocessed_data/saved_dataframe_new.csv', index=False)'''
                os.remove(data_path)
                #obj_mlmodel.reset()
                return {'message': 'Model Trained and Transitioned to Staging Successfully', 
                        'train_R^2': train_r2, 'test_R^2': test_r2}, 200
        except MlflowException as mfe:
            return {'message': 'MLflow Error', 'error': str(mfe)}, 500
        except Exception as e:
            return {'message': 'Internal Server Error', 'error': str(e)}, 500
        
@ns.route('/predict')
class Predict(Resource):
    @api.expect(predict_model)
    def post(self):
        try:
            data = request.get_json()
            if 'inference_row' not in data:
                return {'error': 'No inference_row found'}, 400
            infer_array = data['inference_row']
            if obj_mlmodel.model is None:
                return {'error': """No staging model is loaded. 
                        Train a model first."""}, 400
            
            run_name = f"inference_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            with mlflow.start_run(run_name=run_name) as run:
                y_pred = obj_mlmodel.predict(infer_array)

                mlflow.log_param("inference_input", infer_array)
                
                mlflow.log_param("inference_output", y_pred)

            return {'message': 'Inference Successful', 'prediction': y_pred.item()}, 200
        except Exception as e:
            return {'message': 'Internal Server Error', 'error': str(e)}, 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080, debug=False)

# python app.py
# in browser: http://localhost:8080