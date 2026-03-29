import os
import json
import dill
import pandas as pd
from datetime import datetime

path = os.environ.get('PROJECT_PATH', '.')


def predict():

    def load_model(path_to_model):
        with open(path_to_model, 'rb') as file:
            model = dill.load(file)
        return model


    def predict_tests(model):
        pred_dict = {"car_id": [], "pred": []}
        for file in os.listdir(f"{path}/data/test"):
            with open(os.path.join(f"{path}/data/test", file)) as data_dict:
                data = json.load(data_dict)
                pred_dict["car_id"].append(data['id'])
                df = pd.DataFrame.from_dict([data])
                pred_dict["pred"].append(model.predict(df)[0])
        return pred_dict

    
    def save_as_csv(pred_dict):
        df = pd.DataFrame(pred_dict)
        df.to_csv(os.path.join(os.path.expanduser('~'),
                               f"airflow_hw/data/predictions/preds_{datetime.now().strftime("%Y%m%d%H%M")}.csv"),
                  index=False)
    
    model = load_model(f"{path}/data/models/cars_pipe_{datetime.now().strftime("%Y%m%d%H%M")}.pkl")
    pred_dict = predict_tests(model)
    save_as_csv(pred_dict)



if __name__ == '__main__':
    predict()
