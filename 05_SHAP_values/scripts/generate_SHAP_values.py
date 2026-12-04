import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import shap
import joblib
import argparse
import sys

sys.path.append('/data1/morrisq/chhabrs1/ACCESS-CLASSIFIER/03_train_data/scripts/')
from ensemble_xs import EnsembleClassifier

print('✅ Imports finished')

# ----------------------------
# Prediction function
# ----------------------------
def ensemble_probs(x, ensemble, device, prior_w=None):
    """
    Ensemble-averaged class probabilities, shape (n, n_classes).
    If prior_w is given (per-class factors in model class order), apply the adaptive prior:
        p_adj(c|x) = p(c|x) * w_c / sum_k p(k|x) * w_k
    """
    with torch.no_grad():
        x = torch.from_numpy(x).float().to(device)
        logits_list = ensemble(x)
        probs_list = [F.softmax(logits, dim=1) for logits in logits_list]
        probs = torch.mean(torch.stack(probs_list, dim=2), dim=2).cpu().numpy()
    if prior_w is not None:
        probs = probs * prior_w
        probs = probs / probs.sum(axis=1, keepdims=True)
    return probs

# ----------------------------
# SHAP computation
# ----------------------------
def run_shap_all(test_x, test_y, test_data, col_list, ensemble, device, kmeans_file, label,
                 ctypes, prior_w=None, test_n=None, start=0):
    """
    Compute SHAP values for test samples [start, test_n) using ensemble model.
    Explains the probability of the top class; with prior_w, both the class and the
    probability are taken after the adaptive prior.
    Returns DataFrame with detailed SHAP values.
    """
    fail_samples = []

    # Load background
    print(f"📂 Loading k-means background from {kmeans_file}...", flush=True)
    example_x = joblib.load(kmeans_file)
    if example_x.data.shape[1] != len(col_list):
        raise ValueError(f"Background has {example_x.data.shape[1]} features, model has {len(col_list)}")

    save_link = f"shap_values{label}.csv"
    checkpoint_link = f"shap_values{label}.checkpoint.csv"
    CHECKPOINT_EVERY = 50

    # Resume from checkpoint if one exists
    start_ind = start
    all_shap = pd.DataFrame()
    if __import__('os').path.exists(checkpoint_link):
        all_shap = pd.read_csv(checkpoint_link)
        done_ids = set(all_shap['Sample_ID'].unique())
        # Find how many samples from the front of this chunk are already done
        test_n_full = len(test_y) if test_n is None else min(test_n, len(test_y))
        for i in range(start, test_n_full):
            sid = test_data.iloc[i]['SAMPLE_ID'] if 'SAMPLE_ID' in test_data.columns else test_data.index[i]
            if sid not in done_ids:
                start_ind = i
                break
        else:
            start_ind = test_n_full
        print(f"🔄 Resuming from sample {start_ind + 1} ({len(done_ids)} already done)", flush=True)

    test_n = len(test_y) if test_n is None else min(test_n, len(test_y))
    print(f"🎯 Processing test samples {start_ind + 1}..{test_n}...", flush=True)

    for ind in range(start_ind, test_n):
        print(f"Sample {ind+1}/{test_n}", flush=True)
        single_x = np.array([test_x[ind]])

        # Sample ID
        if 'SAMPLE_ID' in test_data.columns:
            sample_id = test_data.iloc[ind]['SAMPLE_ID']
        else:
            sample_id = test_data.index[ind]

        try:
            # Predicted class (after prior, if given)
            probs = ensemble_probs(single_x, ensemble, device, prior_w)[0]
            pred = int(np.argmax(probs))

            # Function returning probability for predicted class (after prior, if given)
            def spec_prob_function(x):
                return ensemble_probs(x, ensemble, device, prior_w)[:, pred]

            # Compute SHAP values
            explainer = shap.KernelExplainer(spec_prob_function, example_x)
            shap_values = explainer.shap_values(single_x, nsamples=500)

            # Format SHAP values
            shap_df = pd.DataFrame({
                'Sample_ID': sample_id,
                'True_Cancer_Type': test_y[ind],
                'Pred_Class': ctypes[pred],
                'Pred_Prob': probs[pred],
                'Base_Value': float(np.ravel(explainer.expected_value)[0]),
                'Prior_Applied': prior_w is not None,
                'Feature': col_list,
                'Shapley_Value': shap_values[0],
                'Feature_Value': single_x[0],
                'Abs_Shapley': np.abs(shap_values[0])
            })

            all_shap = pd.concat([all_shap, shap_df], ignore_index=True)

        except Exception as e:
            print(f"⚠️ Sample {ind} failed: {e}", flush=True)
            fail_samples.append(ind)
            continue

        # Incremental checkpoint every N samples
        if (ind + 1) % CHECKPOINT_EVERY == 0:
            all_shap.to_csv(checkpoint_link, index=False)
            print(f"💾 Checkpoint saved at sample {ind+1}", flush=True)

    # Save final results and clean up checkpoint
    all_shap.to_csv(save_link, index=False)
    print(f"✅ SHAP values saved to {save_link}", flush=True)
    if __import__('os').path.exists(checkpoint_link):
        __import__('os').remove(checkpoint_link)
        print(f"🗑️ Checkpoint file removed", flush=True)

    # Save failed samples
    if fail_samples:
        fail_df = pd.DataFrame({'sample_index': fail_samples})
        fail_file = f'failed_samples{label}.csv'
        fail_df.to_csv(fail_file, index=False)
        print(f"⚠️ {len(fail_samples)} samples failed - see {fail_file}", flush=True)
    else:
        print("✅ All samples processed successfully", flush=True)

    return all_shap

# ----------------------------
# Main script
# ----------------------------
if __name__ == "__main__":
    torch.manual_seed(3407)
    np.random.seed(0)
    torch.cuda.empty_cache()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    parser = argparse.ArgumentParser(description="SHAP analysis for IMPACT vs ACCESS with feature enrichment")
    parser.add_argument("-c", "--col_list",   required=True, help="CSV file with feature columns")
    parser.add_argument("-e", "--ensemble",   required=True, help="Ensemble model (.pt)")
    parser.add_argument("-x", "--train_data", default=None, help="Unused (background comes from --kmeans_file); kept for old run scripts")
    parser.add_argument("--test_data",        required=True, help="Test data CSV for SHAP analysis")
    parser.add_argument("--kmeans_file",      required=True, help="K-means background file (.bz2)")
    parser.add_argument("-n", "--test_n",     type=int, default=None, help="Limit number of test samples")
    parser.add_argument("--n_chunks",         type=int, default=1,
                        help="Split test samples into this many chunks (for SLURM arrays)")
    parser.add_argument("--chunk",            type=int, default=0,
                        help="Which chunk to run (0-based, e.g. $SLURM_ARRAY_TASK_ID)")
    parser.add_argument("--labels_train",     required=True,
                        help="labels_train_<label>.csv used to train the model; sorted unique "
                             "Cancer_Type = model output class order")
    parser.add_argument("--prior",            default=None,
                        help="Adaptive prior CSV (Cancer_Type, prior_access_over_impact). If given, "
                             "SHAP explains the prior-adjusted probability of the prior-adjusted top class")
    parser.add_argument("-l", "--label",      required=True, help="Label for output files")
    parser.add_argument("--panel",            default=None, choices=["XS", "IM"],
                        help="Restrict test data to XS (ACCESS) or IM (IMPACT) samples only. "
                             "Omit to use all test samples.")
    args = parser.parse_args()

    # Load features
    col_list = list(pd.read_csv(args.col_list)["columns"].values)
    print(f"📋 Loaded {len(col_list)} features")

    # Model class order = LabelEncoder order used in training (sorted unique labels)
    ctypes = sorted(pd.read_csv(args.labels_train, index_col=0).Cancer_Type.unique())
    print(f"📋 {len(ctypes)} classes")

    prior_w = None
    if args.prior is not None:
        prior = pd.read_csv(args.prior).set_index("Cancer_Type")["prior_access_over_impact"]
        no_prior = [c for c in ctypes if c not in prior.index]
        if no_prior:
            raise ValueError(f"No prior for classes {no_prior}")
        prior_w = prior.reindex(ctypes).to_numpy(dtype=float)
        print(f"⚖️ Adaptive prior applied from {args.prior}")

    # Load ensemble model
    ensemble = torch.load(args.ensemble, map_location=device)
    ensemble.eval()
    print("🧠 Ensemble model loaded")

    # Load test data (index_col=0 consumes the first column as index; SAMPLE_ID must be a regular column)
    df_test  = pd.read_csv(args.test_data,  index_col=0, low_memory=False)
    print(f"📂 Test data loaded: {len(df_test)} total samples")

    # Filter test data to panel subset if requested
    if args.panel is not None:
        id_col = "SAMPLE_ID" if "SAMPLE_ID" in df_test.columns else df_test.index.name
        if "SAMPLE_ID" in df_test.columns:
            mask = df_test["SAMPLE_ID"].str.contains(f"-{args.panel}", na=False)
        else:
            mask = df_test.index.str.contains(f"-{args.panel}", na=False)
        df_test = df_test[mask]
        print(f"✅ Filtered to {args.panel} samples: {len(df_test)} samples remaining")
        if len(df_test) == 0:
            raise ValueError(f"No test samples found matching panel '{args.panel}'.")

    # Ensure all features exist (pad missing with 0)
    missing = [c for c in col_list if c not in df_test.columns]
    if missing:
        print(f"⚠️ {len(missing)} model features missing from test data, filled with 0: {missing[:10]}", flush=True)
    for c in missing:
        df_test[c] = 0

    # Exact model column order; astype(float) fails loudly on a non-numeric column
    # instead of silently dropping it and shifting every later feature
    test_x  = df_test[col_list].astype(float).fillna(0).to_numpy()
    test_y  = np.array(df_test["Cancer_Type"]) if "Cancer_Type" in df_test.columns else np.zeros(len(df_test))
    print(f"📂 Test data shape:     {test_x.shape}")

    # Chunking for SLURM arrays
    n_total = len(test_y) if args.test_n is None else min(args.test_n, len(test_y))
    bounds = np.linspace(0, n_total, args.n_chunks + 1).astype(int)
    chunk_start, chunk_end = int(bounds[args.chunk]), int(bounds[args.chunk + 1])
    label = args.label if args.n_chunks == 1 else f"{args.label}_chunk{args.chunk}of{args.n_chunks}"
    print(f"🧩 Chunk {args.chunk}/{args.n_chunks}: samples {chunk_start}..{chunk_end - 1}", flush=True)

    # Run SHAP
    shap_df = run_shap_all(
        test_x=test_x,
        test_y=test_y,
        test_data=df_test,
        col_list=col_list,
        ensemble=ensemble,
        device=device,
        kmeans_file=args.kmeans_file,
        label=label,
        ctypes=ctypes,
        prior_w=prior_w,
        test_n=chunk_end,
        start=chunk_start
    )