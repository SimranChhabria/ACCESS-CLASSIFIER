import pandas as pd
from imblearn.over_sampling import RandomOverSampler
import argparse

def process_data_bal(input_file, n_splits, upsample, label, out_dir, remove=False):
    '''
    process_data_bal will:
      1. filter samples and cancer types
      2. use all data as training set (no train/test split)
      3. oversample training set
      4. save train files
    '''
    im_xs_data = pd.read_csv(input_file, sep=',', index_col=0, low_memory=False)
    im_xs_data = im_xs_data.assign(PATIENT_ID=im_xs_data.SAMPLE_ID.str[:9])
    im_xs_data = im_xs_data.assign(rep_drop=im_xs_data.PATIENT_ID + im_xs_data.Cancer_Type)

    # filter usable samples
    im_xs_data = im_xs_data[(im_xs_data.Classification_Category != 'other') & (im_xs_data.Cancer_Type != 'other')]
    xs_counts = im_xs_data.Cancer_Type.value_counts()
    rel_types = xs_counts[xs_counts >= 25].index.values
    print(len(im_xs_data), len(im_xs_data.Cancer_Type.unique()))
    im_xs_data = im_xs_data[im_xs_data.Cancer_Type.isin(rel_types)]
    print(len(im_xs_data), len(im_xs_data.Cancer_Type.unique()))

    data_train_full = im_xs_data.reset_index(drop=True)

    print(f'\n{"="*60}')
    print('TRAIN SUMMARY')
    print(f'{"="*60}')
    print(f'Total train samples: {len(data_train_full)}')
    print(f'Features: {im_xs_data.shape[1]} columns in input\n')

    for panel in sorted(im_xs_data['GENE_PANEL'].unique()):
        n_train = (data_train_full['GENE_PANEL'] == panel).sum()
        print(f'  {panel}:  train={n_train}')
        train_ct = data_train_full[data_train_full['GENE_PANEL'] == panel]['Cancer_Type'].value_counts(normalize=True).mul(100).round(1)
        print(train_ct.to_string())
        print()

    print(f'{"="*60}')

    # store metadata before dropping
    meta_cols = [
        'SAMPLE_ID', 'PATIENT_ID', 'CANCER_TYPE', 'CANCER_TYPE_DETAILED', 'SAMPLE_TYPE',
        'PRIMARY_SITE', 'METASTATIC_SITE', 'Cancer_Type', 'Classification_Category', 'SEX', 'MONTH_ADDED', 'CVR_TMB_SCORE', 'LogSNV_Mb','LogINDEL_Mb','MSI_SCORE',
        'WEEK_ADDED','CURRENT_AGE_DEID', 'rep_drop','GENE_PANEL','MSI_TYPE','MSI_High','ANCESTRY_LABEL', 'YOST_INDEX_IMPUTED_MEDIAN','MSI_Score','panel_id'
    ]

    cols_in_meta = im_xs_data.columns.intersection(meta_cols)

    xs_labels_train = data_train_full.Cancer_Type
    xs_ctypes       = set(xs_labels_train)

    meta_train = data_train_full[cols_in_meta]
    ft_train   = data_train_full.drop(columns=list(cols_in_meta))

    # optionally remove constant columns
    if remove:
        drop_cols = [col for col in ft_train.columns if len(set(ft_train[col])) == 1]
        ft_train = ft_train.drop(columns=drop_cols)
        pd.DataFrame(drop_cols).to_csv(out_dir + 'dropped_cols.csv')

    # oversample train to upsample per class
    sampling_dic = {i: max(list(xs_labels_train).count(i), upsample) for i in xs_ctypes}
    ros = RandomOverSampler(random_state=0, sampling_strategy=sampling_dic)
    data_bal, labels_bal = ros.fit_resample(ft_train, xs_labels_train)
    meta_bal, _          = ros.fit_resample(meta_train, xs_labels_train)

    data_train_labelled = pd.concat([meta_bal.reset_index(drop=True), data_bal.reset_index(drop=True)], axis=1)
    data_train_labelled['Cancer_Type'] = labels_bal.values

    # # save
    data_train_labelled.to_csv(out_dir + f'ft_train_labelled{label}.csv', header=True, index=True)
    data_bal.to_csv(out_dir + f'ft_train{label}.csv', header=True, index=True)
    labels_bal.to_csv(out_dir + f'labels_train{label}.csv', header=True, index=True)
    print(f'\nSaved outputs to {out_dir}')

    # data_train_labelled.to_csv(out_dir + f'ft_test_labelled{label}.csv', header=True, index=True)
    # data_bal.to_csv(out_dir + f'ft_test{label}.csv', header=True, index=True)
    # labels_bal.to_csv(out_dir + f'labels_test{label}.csv', header=True, index=True)
    # print(f'\nSaved outputs to {out_dir}')


if __name__ == '__main__':
    n_splits = 10
    upsample = 350
    parser = argparse.ArgumentParser(description="Run GDD-ALL combined split")
    parser.add_argument("-i", "--input_file", help="Input file path")
    parser.add_argument("-o", "--output_dir", help="Output directory path")
    parser.add_argument("-l", "--label", default="", help="Label for output files")
    args = parser.parse_args()

    label = f"_{args.label}" if args.label else ""
    process_data_bal(args.input_file, n_splits, upsample, label, args.output_dir, remove=True)
