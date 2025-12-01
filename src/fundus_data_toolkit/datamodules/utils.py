from typing import List

from lightning import LightningDataModule
from nntools.dataset.utils.concat import concat_datasets_if_needed
from torch.utils.data import DataLoader

from fundus_data_toolkit.datamodules.common import FundusDatamodule


# https://github.com/Lightning-AI/pytorch-lightning/blob/master/src/lightning/pytorch/trainer/call.py#L102
class MergedDatamodule(LightningDataModule):
    def __init__(self, datamodules: list[FundusDatamodule], separate_test_sets: bool = True):
        if len(datamodules) == 0:
            raise ValueError("No datamodules to merge.")

        if len(datamodules) == 1:
            return datamodules[0]

        if not all(isinstance(dm, FundusDatamodule) for dm in datamodules):
            raise ValueError("All datamodules must be of type FundusDatamodule")

        common = {
            "img_size": set([tuple(dm.img_size) for dm in datamodules]),
            "batch_size": set([dm.batch_size for dm in datamodules]),
            "eval_batch_size": set([dm.eval_batch_size for dm in datamodules]),
            "num_workers": set([dm.num_workers for dm in datamodules]),
            "persistent_workers": set([dm.persistent_workers for dm in datamodules]),
        }

        for key, value in common.items():
            if len(value) != 1:
                raise ValueError(f"All datamodules must have the same `{key}` value.")

        self.img_size = datamodules[0].img_size
        self.batch_size = datamodules[0].batch_size
        self.eval_batch_size = datamodules[0].eval_batch_size
        self.num_workers = datamodules[0].num_workers
        self.persistent_workers = datamodules[0].persistent_workers

        self.datamodules = datamodules
        self.separate_test_sets = separate_test_sets
        self.train = None
        self.val = None
        self.test = None

    def setup(self, stage: str):
        for dm in self.datamodules:
            dm.setup(stage)

        if stage == "fit":
            self.train = concat_datasets_if_needed([dm.train for dm in self.datamodules if dm.train is not None])
        if stage == "validate":
            self.val = concat_datasets_if_needed([dm.val for dm in self.datamodules if dm.val is not None])
        if stage == "test":
            if self.separate_test_sets:
                self.test = [dm.test for dm in self.datamodules if dm.test is not None]
            else:
                self.test = concat_datasets_if_needed([dm.test for dm in self.datamodules if dm.test is not None])

    def setup_all(self):
        self.setup("fit")
        self.setup("validate")
        self.setup("test")
        return self

    def train_dataloader(self) -> DataLoader:
        if self.train is None:
            raise ValueError("Train dataset is not created yet.")
        return DataLoader(
            self.train,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            persistent_workers=self.persistent_workers and self.num_workers > 0,
            pin_memory=True,
        )

    def val_dataloader(self, shuffle=True, persistent_workers=True) -> DataLoader:
        if self.val is None:
            raise ValueError("Valid dataset is not created yet.")
        return DataLoader(
            self.val,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            persistent_workers=self.persistent_workers and persistent_workers and self.num_workers > 0,
            pin_memory=True,
        )

    def test_dataloader(self, shuffle=False) -> DataLoader | list[DataLoader]:
        if self.test is None:
            raise ValueError("Test dataset is not created yet.")

        if isinstance(self.test, list):
            return [
                DataLoader(
                    ds,
                    batch_size=self.eval_batch_size,
                    num_workers=self.num_workers,
                    shuffle=shuffle,
                    persistent_workers=True,
                    pin_memory=True,
                )
                for ds in self.test
            ]

        return DataLoader(
            self.test,
            batch_size=self.eval_batch_size,
            num_workers=self.num_workers,
            shuffle=shuffle,
            persistent_workers=False,
            pin_memory=True,
        )


def merge_existing_datamodules(
    datamodules: List[FundusDatamodule], separate_test_sets: bool = True
) -> FundusDatamodule:
    if len(datamodules) == 1:
        return datamodules[0]

    new_datamodule = MergedDatamodule(datamodules, separate_test_sets=separate_test_sets)

    return new_datamodule
