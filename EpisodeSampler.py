import torch

import random
import typing

import itertools

class EpisodeSampler(torch.utils.data.BatchSampler):
    """Sample data to form a classification task

    Args:
        data_source (Dataset): dataset to sample from
    """
    def __init__(self, sampler: torch.utils.data.Sampler[typing.List[int]],
                 num_ways: int, num_samples_per_class_k: int,
                 num_samples_per_class_v: int, drop_last: bool = True,
                 replacement: bool = True, fill_v: bool = True,
                 dataset_weights: typing.Optional[typing.List[float]] = None,
                 generator: typing.Optional[typing.Generator] = None,
                 random_seed: typing.Optional[float] = None,
                 is_test: typing.Optional[bool] = False) -> None:
        super().__init__(sampler=sampler, batch_size=num_ways, drop_last=drop_last)
        
        self.num_ways = num_ways
        self.num_samples_per_class_k = num_samples_per_class_k
        self.num_samples_per_class_v = num_samples_per_class_v
        self.num_samples_per_class = self.num_samples_per_class_k + self.num_samples_per_class_v

        self.replacement = replacement
        self.fill_v = fill_v
        self.dataset_weights = dataset_weights

        self.generator = generator if generator is not None else torch.Generator()
        self.random_seed = random_seed
        self.is_test = is_test
        
        # create a list of dictionary, each has:
        # - key = label
        # - value = img_idx
        self.class_img_idx = [None] * len(sampler.data_source.datasets)
        j = 0 # track the length of each dataset
        for dataset_id in range(len(sampler.data_source.datasets)):
            self.class_img_idx[dataset_id] = {}
            for i in range(len(self.sampler.data_source.datasets[dataset_id])):
                label_idx = self.sampler.data_source.datasets[dataset_id].targets[i]
                if label_idx not in self.class_img_idx[dataset_id]:
                    self.class_img_idx[dataset_id][label_idx] = []

                self.class_img_idx[dataset_id][label_idx].append(i + j)
            j += len(sampler.data_source.datasets[dataset_id])

    def __iter__(self) -> typing.Iterator[typing.List[int]]:

        if self.random_seed:
            random.seed(self.random_seed)

        if self.is_test:
            # 1. Create a list of all possible task IDs
            task_ids = list(range(len(self.sampler.data_source.datasets)))

            # 2. Shuffle this list to randomize the order of tasks
            random.shuffle(task_ids)

            # 3. Iterate through the shuffled list of tasks
            for dataset_id in task_ids:

                # Check if there are enough classes in the dataset
                available_labels = list(self.class_img_idx[dataset_id].keys())
                if len(available_labels) < self.num_ways:
                    # This task doesn't have enough classes to form an episode, so we skip it.
                    continue

                # Sample exactly `num_ways` labels
                all_label_combinations = itertools.combinations(available_labels, self.num_ways)

                for labels_tuple in all_label_combinations:
                    labels = list(labels_tuple)

                    batch: typing.List[int] = []

                    # This block for handling small classes remains the same
                    minimal_label_size = self.num_samples_per_class
                    for label in labels:
                        img_indices = self.class_img_idx[dataset_id][label]
                        img_indices_len = len(img_indices)
                        if img_indices_len < minimal_label_size:
                            minimal_label_size = img_indices_len

                    for label in labels:
                        img_indices = self.class_img_idx[dataset_id][label]
                        img_indices_len = min(len(img_indices), minimal_label_size)

                        if img_indices_len < 2:
                            break
                        if img_indices_len < self.num_samples_per_class:
                            if not self.replacement:
                                break

                            if self.fill_v:
                                if img_indices_len < self.num_samples_per_class_k + 1:
                                    tmp_batch = random.sample(population=img_indices, k=img_indices_len)
                                    k_batch = tmp_batch[:img_indices_len - 1]
                                    v_batch = tmp_batch[img_indices_len - 1:]
                                    random.shuffle(k_batch)
                                    while len(k_batch) < self.num_samples_per_class_k:
                                        if self.num_samples_per_class_k - len(k_batch) <= len(k_batch):
                                            k_batch.extend(k_batch[:self.num_samples_per_class_k - len(k_batch)])
                                        else:
                                            k_batch.extend(k_batch)


                                else:
                                    v_size = max(img_indices_len - self.num_samples_per_class_k, 1)
                                    tmp_batch = random.sample(population=img_indices,
                                                              k=self.num_samples_per_class_k + v_size)
                                    k_batch = tmp_batch[:self.num_samples_per_class_k]
                                    v_batch = tmp_batch[self.num_samples_per_class_k:]

                                random.shuffle(v_batch)
                                while len(v_batch) < self.num_samples_per_class_v:
                                    if self.num_samples_per_class_v - len(v_batch) <= len(v_batch):
                                        v_batch.extend(v_batch[:self.num_samples_per_class_v - len(v_batch)])
                                    else:
                                        v_batch.extend(v_batch)
                            else:
                                if img_indices_len < self.num_samples_per_class_v + 1:
                                    tmp_batch = random.sample(population=img_indices, k=img_indices_len)
                                    v_batch = tmp_batch[:img_indices_len - 1]
                                    k_batch = tmp_batch[img_indices_len - 1:]
                                    random.shuffle(v_batch)
                                    while len(v_batch) < self.num_samples_per_class_v:
                                        if self.num_samples_per_class_v - len(v_batch) <= len(v_batch):
                                            v_batch.extend(v_batch[:self.num_samples_per_class_v - len(v_batch)])
                                        else:
                                            v_batch.extend(v_batch)

                                else:
                                    k_size = max(img_indices_len - self.num_samples_per_class_v, 1)
                                    tmp_batch = random.sample(population=img_indices,
                                                              k=self.num_samples_per_class_v + k_size)
                                    v_batch = tmp_batch[:self.num_samples_per_class_v]
                                    k_batch = tmp_batch[self.num_samples_per_class_v:]

                                random.shuffle(k_batch)
                                while len(k_batch) < self.num_samples_per_class_k:
                                    if self.num_samples_per_class_k - len(k_batch) <= len(k_batch):
                                        k_batch.extend(k_batch[:self.num_samples_per_class_k - len(k_batch)])
                                    else:
                                        k_batch.extend(k_batch)
                            batch.extend(k_batch)
                            batch.extend(v_batch)
                        else:
                            batch.extend(random.sample(population=img_indices, k=self.num_samples_per_class))

                    # Only yield a complete batch
                    if len(batch) == self.num_ways * self.num_samples_per_class:
                        yield batch

        else:
            while (True):
                # randomly sample a dataset
                if self.dataset_weights:
                    dataset_id = \
                    random.choices(range(len(self.sampler.data_source.datasets)), weights=self.dataset_weights, k=1)[0]

                else:
                    dataset_id = random.randint(a=0, b=len(self.sampler.data_source.datasets) - 1)

                # Check if there are enough classes in the dataset
                available_labels = list(self.class_img_idx[dataset_id].keys())

                if len(available_labels) < self.num_ways:
                    continue  # Skip to another dataset if not enough labels are available

                # Sample exactly `num_ways` labels
                labels = random.sample(available_labels, k=self.num_ways)

                # variable to store idx
                batch: typing.List[int] = []

                minimal_label_size = self.num_samples_per_class
                for label in labels:
                    img_indices = self.class_img_idx[dataset_id][label]
                    img_indices_len = len(img_indices)
                    if img_indices_len < minimal_label_size:
                        minimal_label_size = img_indices_len

                for label in labels:

                    img_indices = self.class_img_idx[dataset_id][label]
                    img_indices_len = min(len(img_indices), minimal_label_size)

                    if img_indices_len < 2:
                        break
                    if img_indices_len < self.num_samples_per_class:
                        if not self.replacement:
                            break
                        if self.fill_v:
                            if img_indices_len < self.num_samples_per_class_k + 1:
                                tmp_batch = random.sample(population=img_indices, k=img_indices_len)
                                k_batch = tmp_batch[:img_indices_len - 1]
                                v_batch = tmp_batch[img_indices_len - 1:]
                                random.shuffle(k_batch)
                                while len(k_batch) < self.num_samples_per_class_k:
                                    if self.num_samples_per_class_k - len(k_batch) <= len(k_batch):
                                        k_batch.extend(k_batch[:self.num_samples_per_class_k - len(k_batch)])
                                    else:
                                        k_batch.extend(k_batch)


                            else:
                                v_size = max(img_indices_len - self.num_samples_per_class_k, 1)
                                tmp_batch = random.sample(population=img_indices, k=self.num_samples_per_class_k + v_size)
                                k_batch = tmp_batch[:self.num_samples_per_class_k]
                                v_batch = tmp_batch[self.num_samples_per_class_k:]

                            random.shuffle(v_batch)
                            while len(v_batch) < self.num_samples_per_class_v:
                                if self.num_samples_per_class_v - len(v_batch) <= len(v_batch):
                                    v_batch.extend(v_batch[:self.num_samples_per_class_v - len(v_batch)])
                                else:
                                    v_batch.extend(v_batch)
                        else:
                            if img_indices_len < self.num_samples_per_class_v + 1:
                                tmp_batch = random.sample(population=img_indices, k=img_indices_len)
                                v_batch = tmp_batch[:img_indices_len - 1]
                                k_batch = tmp_batch[img_indices_len - 1:]
                                random.shuffle(v_batch)
                                while len(v_batch) < self.num_samples_per_class_v:
                                    if self.num_samples_per_class_v - len(v_batch) <= len(v_batch):
                                        v_batch.extend(v_batch[:self.num_samples_per_class_v - len(v_batch)])
                                    else:
                                        v_batch.extend(v_batch)

                            else:
                                k_size = max(img_indices_len - self.num_samples_per_class_v, 1)
                                tmp_batch = random.sample(population=img_indices, k=self.num_samples_per_class_v + k_size)
                                v_batch = tmp_batch[:self.num_samples_per_class_v]
                                k_batch = tmp_batch[self.num_samples_per_class_v:]

                            random.shuffle(k_batch)
                            while len(k_batch) < self.num_samples_per_class_k:
                                if self.num_samples_per_class_k - len(k_batch) <= len(k_batch):
                                    k_batch.extend(k_batch[:self.num_samples_per_class_k - len(k_batch)])
                                else:
                                    k_batch.extend(k_batch)

                        batch.extend(k_batch)
                        batch.extend(v_batch)

                    else:
                        batch.extend(random.sample(population=img_indices,
                                                   k=self.num_samples_per_class))


                if len(batch) == self.num_ways * self.num_samples_per_class:
                    yield batch


