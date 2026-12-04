import sys, os
import numpy as np 
import pandas as pd 
import joblib
import torch 
import torch.nn as nn 
import torch.nn.functional as F 

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

class MLP(torch.nn.Module):
    def __init__(self, num_fc_layers, num_fc_units, dropout_rate, n_features, n_types):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(n_features, num_fc_units))
        for _ in range(num_fc_layers):
            self.layers.append(nn.Linear(num_fc_units, num_fc_units))
            self.layers.append(nn.ReLU(True))
            self.layers.append(nn.Dropout(p=dropout_rate))
        self.layers.append(nn.Linear(num_fc_units, n_types))

    def forward(self, x): 
        for layer in self.layers: 
            x = layer(x)
        return x

class EnsembleClassifier(nn.Module): 
    def __init__(self, model_list): 
        super(EnsembleClassifier, self).__init__()
        self.model_list = model_list

    def forward(self, x): 
        logit_list = [] 
        for model in self.model_list: 
            model.eval()
            logits = model(x)
            logit_list.append(logits)
        return logit_list 

def process_data_batch(single_data, colnames):
    if 'CANCER_TYPE' not in single_data.columns:
        single_data = single_data.assign(CANCER_TYPE='NA')
    if 'Classification_Category' not in single_data.columns:
        single_data = single_data.assign(Classification_Category='NA')
    values = []
    for _, row in single_data.iterrows():
        sample_values = [row[col] if col in single_data.columns else 0 for col in colnames]
        values.append(sample_values)
    values_df = pd.DataFrame(values, columns=colnames)
    return single_data, values_df

def pred_results_batch(model, data, ctypes):
    fold_logits = model(data)
    probs_list = [F.softmax(logits, dim=1) for logits in fold_logits]
    fold_preds = [torch.max(probs_list[i], 1)[1].cpu().data.numpy() for i in range(len(probs_list))]
    probs_tensor = torch.stack(probs_list, dim=2)
    probs = torch.mean(probs_tensor, dim=2)
    allprobs = probs.cpu().data.numpy()

    top_preds, top_probs, pred_labels = [], [], []
    for sample_probs in allprobs:
        sample_top_probs = sorted(sample_probs, reverse=True)[:3]
        sample_top_preds = sorted(range(len(sample_probs)), key=lambda x: sample_probs[x], reverse=True)[:3]
        sample_pred_labels = [ctypes[int(pred)] for pred in sample_top_preds]
        top_probs.append(sample_top_probs)
        top_preds.append(sample_top_preds)
        pred_labels.append(sample_pred_labels)

    return top_preds, top_probs, pred_labels, allprobs

def str_format(raw_list, round_int=4):
    return ["{:.2e}".format(i) if str(round(i, round_int))[:4] == '0.00' else str(round(i, round_int)) for i in raw_list]

if __name__ == "__main__":
    torch.manual_seed(3407)
    np.random.seed(0)

    if len(sys.argv) < 6:
        raise Exception("Usage: run_test_samples.py <model_path> <test_csv> <out_csv> <train_dir> <train_label>")

    model_path = sys.argv[1]
    predict_single_fn = sys.argv[2]
    final_res_fn = sys.argv[3]
    train_dir = sys.argv[4]
    train_label = sys.argv[5]

    single_data = pd.read_csv(predict_single_fn)


    #---- GDD-ENS ---#
    # feature order = column order of the training matrix (index_col=0 drops the saved index column)
    colnames = pd.read_csv(os.path.join(train_dir, f"ft_train_{train_label}.csv"), index_col=0, nrows=0).columns.values
    # class order = LabelEncoder order used in training, i.e. sorted unique training labels
    ctypes = sorted(pd.read_csv(os.path.join(train_dir, f"labels_train_{train_label}.csv"), index_col=0).Cancer_Type.unique())
    print('n_features =', len(colnames), '| n_types =', len(ctypes))

   
    single_data, gdd_input = process_data_batch(single_data, colnames)

    batch_size = 128
    num_samples = len(gdd_input)

    all_preds = []
    all_probs = []
    all_pred_labels = []
    all_allprobs = []

    gdd_model = torch.load(model_path, map_location=torch.device(device))
    gdd_model.eval()
    print('Model loaded:', model_path)

    for i in range(0, num_samples, batch_size):
        batch_end = min(i + batch_size, num_samples)
        batch_data = gdd_input.iloc[i:batch_end]
        gdd_batch = torch.from_numpy(np.array(batch_data)).float().to(device)
        preds, probs, pred_label, allprobs = pred_results_batch(gdd_model, gdd_batch, ctypes)
        all_preds.extend(preds)
        all_probs.extend(probs)
        all_pred_labels.extend(pred_label)
        all_allprobs.extend(allprobs)

    results_df = pd.DataFrame({
        'preds': all_preds,
        'probs': all_probs,
        'pred_labels': all_pred_labels
    })

    final_cols = ['SAMPLE_ID', 'Cancer_Type', 'Classification_Category', 
                  'Pred1', 'Conf1', 'Pred2', 'Conf2', 'Pred3', 'Conf3'] + ctypes
    final_results = []

    for i in range(len(single_data)):
        sample_data = single_data.iloc[i]
        res = results_df.iloc[i]
        prob_form = str_format(res['probs'])
        allprobs_form = str_format(list(all_allprobs[i]), round_int=6)

        final_res = [
            sample_data['SAMPLE_ID'],
            sample_data['Cancer_Type'],
            sample_data['Classification_Category'],
            res['pred_labels'][0], prob_form[0],
            res['pred_labels'][1], prob_form[1],
            res['pred_labels'][2], prob_form[2]
        ] + allprobs_form

        final_results.append(final_res)

    final_df = pd.DataFrame(final_results, columns=final_cols)
    final_df.to_csv(final_res_fn, index=False)
    print(f"Predictions saved to {final_res_fn}")
