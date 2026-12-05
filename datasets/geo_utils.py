import os
import pandas as pd
import torch
from torch.utils.data import Dataset
import typing
import glob
import numpy as np

from sklearn.preprocessing import MinMaxScaler

from _utils import normalize_labels

MIN_SAMPLES = 10


def check_folder(folder, samples_name_replace=None, old_format=False):
    """Check that samples and targets files exist and return them."""
    samples_path = glob.glob(os.path.join(folder, "*_supp_filtered_processed.csv"))
    targets_path = glob.glob(os.path.join(folder, "*_matrix_filtered_processed.csv"))
    if old_format:
        samples_path = glob.glob(os.path.join(folder, "*_chosen_genes.csv"))
        targets_path = glob.glob(os.path.join(folder, "*_matrix_filtered.csv"))
    if len(samples_path) > 0 and len(targets_path) > 0:
        samples_path = samples_path[0]
        targets_path = targets_path[0]
        if samples_name_replace:
            samples_path = samples_path.replace(samples_name_replace, "")
        return samples_path, targets_path

    return None, None


def load_geo_datasets_folder(root_dir, genes, transform=None, use_all_genes=False, grouping_df=None, standardize=False,
                             attempt_merging=False, old_format=False, permutation=False):
    datasets = []
    folders = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
    for folder in folders:
        if grouping_df is not None:
            grouping_info = None
            short_folder = os.path.join(os.path.split(root_dir)[-1], folder)
            for cur_grouping_df in grouping_df:
                if short_folder in cur_grouping_df.index:
                    grouping_info = cur_grouping_df.loc[short_folder]
                    if len(grouping_info.shape) == 2:
                        grouping_info = grouping_info.iloc[0]
                        break
            if grouping_info is None:
                continue

        folder_path = os.path.join(root_dir, folder)
        # Assuming one file contains samples and another file contains multiple targets
        if not use_all_genes:
            samples_file, targets_file = check_folder(folder_path, old_format=old_format)
        else:
            samples_file, targets_file = check_folder(folder_path, samples_name_replace="_chosen_genes",
                                                     old_format=old_format)

        if samples_file and targets_file:
            # Load samples and targets from CSV files
            samples_df = pd.read_csv(samples_file, index_col=0)
            targets_df = pd.read_csv(targets_file, index_col=0)


            shared_samples = targets_df.index.intersection(samples_df.columns)
            samples_df = samples_df[shared_samples]
            targets_df = targets_df.loc[shared_samples]

            if permutation:
                # Shuffle the target values while keeping the index, breaking the sample-target link
                shuffled_values = np.random.permutation(targets_df.values)
                targets_df = pd.DataFrame(shuffled_values, index=targets_df.index, columns=targets_df.columns)

            # Filter the samples using pre-defined genes (features).
            # The genes were chosen to maximize the variance across many datasets.
            samples_df = samples_df.groupby(level=0).first().join(
                pd.DataFrame(genes, index=genes, columns=["Gene ID"]), how="right").set_index("Gene ID").fillna(0)

            if (samples_df == 0).all().all():
                continue

            if standardize:
                scaler = MinMaxScaler()
                samples_df = pd.DataFrame(scaler.fit_transform(samples_df),
                                          index=samples_df.index, columns=samples_df.columns)
                samples_df = pd.DataFrame(scaler.fit_transform(samples_df.T).T,
                                          index=samples_df.index, columns=samples_df.columns)


            # Append data to class lists
            if grouping_df is not None:
                if not pd.isnull(grouping_info["grouping_fields"]):
                    grouping_col_index = [int(col) for col in str(grouping_info["grouping_fields"]).split(";")]
                else:
                    grouping_col_index = []
                prediction_fields = str(grouping_info["prediction_fields"]).split(";")
                if len(prediction_fields) > len(targets_df.columns):
                    if len(targets_df.columns) == 1:
                        prediction_fields = [0]
                    else:
                        continue
                if len(grouping_col_index) > len(targets_df.columns):
                    continue
                for col_index in prediction_fields:
                    if int(col_index) >= len(targets_df.columns):
                        continue
                    col = targets_df.columns[int(col_index)]
                    grouping_col = []
                    if len(grouping_col_index) > 0:
                        grouping_col_index_without_pred = [i for i in grouping_col_index if i != int(col_index) and i < len(targets_df.columns)]
                        if len(grouping_col_index_without_pred) > 0:
                            grouping_col = [targets_df.columns[i] for i in grouping_col_index_without_pred]
                    if len(grouping_col) > 0:
                        small_groups = 0
                        for group_key, group_df in targets_df.groupby(grouping_col):
                            if len(group_df) < MIN_SAMPLES:
                                small_groups += 1

                        if small_groups > 0.5 * len(targets_df.groupby(grouping_col)) and attempt_merging:
                            datasets.append(GEODataset(samples_df.to_numpy(dtype=np.float32).T,
                                                       targets_df[col].astype("category").cat.codes.values, transform,
                                                       folder_path, targets_df[col].values.astype("str")))

                        else:
                            for group_key, group_df in targets_df.groupby(list(grouping_col)):
                                datasets.append(GEODataset(samples_df[group_df.index].to_numpy(dtype=np.float32).T,
                                                           group_df[col].astype("category").cat.codes.values, transform,
                                                           folder_path,
                                                           (group_df[col].astype(str) + ";" + ";".join([str(x) for x in group_key])).values.astype("str")))
                    else:
                        datasets.append(GEODataset(samples_df.to_numpy(dtype=np.float32).T,
                                                   targets_df[col].astype("category").cat.codes.values, transform,
                                                   folder_path, targets_df[col].values.astype("str")))
            else:
                for col in targets_df.columns:
                    datasets.append(GEODataset(samples_df.to_numpy(dtype=np.float32).T,
                                               targets_df[col].astype("category").cat.codes.values, transform,
                                               folder_path, targets_df[col].values.astype("str")))


    return datasets


class GEODataset(Dataset):
    def __init__(self, samples, targets, transform=None, folder=None, orig_targets=None):
        """
        Args:
            root_dir (str): Directory with all the data folders.
            transform (callable, optional): Optional transform to be applied
                on a sample.
        """
        self.transform = transform
        self.samples = samples
        self.targets = targets
        self.folder = folder
        self.orig_targets = orig_targets
        self.tasks = []

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        target = self.targets[idx]
        if self.transform:
            sample = self.transform(sample)
        return (sample, target), self.folder, self.orig_targets[idx]

    def get_dim(self):
        return self.samples.shape[1]


def get_genes(file_path):
    genes_file = pd.read_excel(file_path)
    if genes_file.shape[1] == 1:
        return genes_file.iloc[:, 0].dropna().values
    return genes_file.set_index(genes_file.columns[0]).index.values

def get_gene_names(file_path, genes_path):
    genes = get_genes(genes_path)
    gene_names_df = pd.read_csv(file_path, sep="\t", index_col=0)
    return gene_names_df.loc[genes]



def train_val_split_geo(eps_data: typing.List[torch.Tensor], k_shot: int) -> typing.Dict[str, torch.Tensor]:
    """Split data into train and validation

    Args:
        eps_data: a list of 2 tensors:
            + first tensor: data
            + second tensor: labels
        k_shot: number of training data per class
        shuffle: shuffle data before splitting

    Returns: a dictionary containing data splitted
    """
    # get information of vector size
    vector_len = len(eps_data[0][0])

    # get labels
    labels, num_classes = normalize_labels(labels=eps_data[1])

    v_shot = int(labels.numel() / num_classes) - k_shot

    data = {
        'x_t': torch.empty(size=(num_classes, k_shot, vector_len), device=eps_data[0].device),
        'x_v': torch.empty(size=(num_classes, v_shot, vector_len), device=eps_data[0].device),
        'y_t': torch.empty(size=(num_classes * k_shot,), dtype=torch.int64, device=eps_data[1].device),
        'y_v': torch.empty(size=(num_classes * v_shot,), dtype=torch.int64, device=eps_data[1].device)
    }
    for cls_id in range(num_classes):
        X = eps_data[0][labels == cls_id]
        data['x_t'][cls_id, :, :] = X[:k_shot]
        data['x_v'][cls_id, :, :] = X[k_shot:]

        data['y_t'][k_shot * cls_id: k_shot * (cls_id + 1)] = torch.tensor(data=[cls_id] * k_shot, dtype=torch.int64, device=labels.device)
        data['y_v'][v_shot * cls_id: v_shot * (cls_id + 1)] = torch.tensor(data=[cls_id] * v_shot, dtype=torch.int64, device=labels.device)

    data['x_t'] = data['x_t'].view(num_classes * k_shot, vector_len)
    data['x_v'] = data['x_v'].view(num_classes * v_shot, vector_len)

    return data

