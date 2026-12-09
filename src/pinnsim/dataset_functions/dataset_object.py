import torch
from torch.utils.data import Dataset

from pinnsim.configurations.component_registry import build_component_model_from_config
from .dataset_handling import load_dataset_raw


class TrajectoryDataset(Dataset):
    def __init__(self, dataset):
        # "component_type" defaults to "Generator" for backward compatibility
        # with datasets pickled before GFM support was added (they don't
        # carry this key). The component config itself is still stored under
        # the "generator_config" key regardless of component type, so that
        # config==config comparisons elsewhere (setup_functions.py) keep working
        # unchanged.
        component_type = dataset.get("component_type", "Generator")
        self.component_type = component_type
        self.component_model = build_component_model_from_config(
            component_type=component_type, config=dataset["generator_config"]
        )

        self.time = dataset["time"]
        self.state_initial = dataset["state_initial"]
        self.control_input = dataset["control_input"]
        self.state_result = dataset["state_result"]
        self.state_equilibrium = dataset["state_equilibrium"]
        self.voltage_parametrisation = dataset["voltage_parametrisation"]
        self.theta_result = dataset["theta_result"]
        self.V_result = dataset["V_result"]
        # Present only for trajectory-based datasets (see
        # dataset_generation_sm9.generate_trajectory_dataset); None for every
        # existing dataset, which keeps split_dataset_80_20 the default there.
        self.trajectory_id = dataset.get("trajectory_id", None)

        self.d_dt_state_initial = self.component_model.update_function(
            time=self.time * 0.0,
            state=self.state_initial,
            control_input=self.control_input,
            theta=self.voltage_parametrisation[:, 0:1],
            V=self.voltage_parametrisation[:, 1:2],
        )
        self.d_dt_state_result = self.component_model.update_function(
            time=self.time,
            state=self.state_result,
            control_input=self.control_input,
            theta=self.theta_result,
            V=self.V_result,
        )

        self.prediction_updated = False
        self.state_prediction = torch.zeros(self.state_result.shape)
        self.d_dt_state_prediction = torch.zeros(self.state_result.shape)
        self.update_function_prediction = torch.zeros(self.state_result.shape)

        self.state_error = torch.zeros(self.state_result.shape)
        self.lhs_error = torch.zeros(self.state_result.shape)
        self.rhs_error = torch.zeros(self.state_result.shape)
        self.physics_error = torch.zeros(self.state_result.shape)

    def to(self, device):
        """
        Move every tensor attribute (including the dataset's own component
        model, a separate GFMModel/GeneratorModel instance from any
        nn_model's) to `device` in place -- needed for GPU training. Call once per
        underlying TrajectoryDataset (not per Subset -- a Subset returned by
        split_dataset_80_20/sample_dataset_size shares the same underlying
        object via its `.dataset` attribute, so moving the base dataset
        moves every split that references it).
        """
        tensor_attrs = [
            "time",
            "state_initial",
            "control_input",
            "state_result",
            "state_equilibrium",
            "voltage_parametrisation",
            "theta_result",
            "V_result",
            "d_dt_state_initial",
            "d_dt_state_result",
            "state_prediction",
            "d_dt_state_prediction",
            "update_function_prediction",
            "state_error",
            "lhs_error",
            "rhs_error",
            "physics_error",
        ]
        for attr in tensor_attrs:
            setattr(self, attr, getattr(self, attr).to(device))
        self.component_model = self.component_model.to(device)
        return self

    def __len__(self):
        return self.time.shape[0]

    def __getitem__(self, idx):
        return (
            self.time[idx, :],
            self.state_initial[idx, :],
            self.control_input[idx, :],
            self.voltage_parametrisation[idx, :],
            self.state_result[idx, :],
        )

    def getitem2(self, idx):
        return (
            self.time[idx : idx + 1, :],
            self.state_initial[idx : idx + 1, :],
            self.control_input[idx : idx + 1, :],
            self.voltage_parametrisation[idx : idx + 1, :],
            self.state_result[idx : idx + 1, :],
        )

    def __repr__(self):
        return f"Dataset for {self.component_model.__repr__()}."

    def split_dataset_80_20(self, dataset_size, seed):
        if seed is None:
            seed = torch.randint(low=1000000, high=100000000, size=(1,)).item()

        assert dataset_size <= self.__len__()

        dataset_training, dataset_validation, _ = torch.utils.data.random_split(
            dataset=self,
            lengths=[
                int(dataset_size * 0.8),
                int(dataset_size * 0.2),
                self.__len__() - dataset_size,
            ],
            generator=torch.Generator().manual_seed(seed),
        )
        return dataset_training, dataset_validation

    def split_dataset_by_trajectory(self, dataset_size, seed, share_training=0.8):
        """
        80/20 split that keeps whole trajectories together, for datasets
        generated by dataset_generation_sm9.generate_trajectory_dataset.

        Those datasets integrate one trajectory and emit one row per sample
        time, so the rows of a trajectory share x0, u and Xi and differ only
        in t. A row-wise split (split_dataset_80_20) then puts rows of the
        same trajectory in both halves: with 40 rows per trajectory the
        chance a trajectory is absent from the validation half is
        0.8^40 ~ 1e-4, so validation measures interpolation in t along
        trajectories already trained on, rather than generalisation to new
        ones. Splitting on the trajectory id removes that overlap.

        Falls back to split_dataset_80_20 with a warning if the dataset
        carries no trajectory_id, so this is safe to call for any dataset.
        """
        if self.trajectory_id is None:
            print(
                "  split_dataset_by_trajectory: dataset has no trajectory_id, "
                "falling back to the row-wise split.",
                flush=True,
            )
            return self.split_dataset_80_20(dataset_size=dataset_size, seed=seed)

        if seed is None:
            seed = torch.randint(low=1000000, high=100000000, size=(1,)).item()
        assert dataset_size <= self.__len__()

        ids = self.trajectory_id[:, 0]
        unique_ids = torch.unique(ids)
        generator = torch.Generator().manual_seed(seed)
        shuffled = unique_ids[torch.randperm(unique_ids.shape[0], generator=generator)]
        n_training_ids = int(round(shuffled.shape[0] * share_training))
        training_ids = set(shuffled[:n_training_ids].tolist())

        indices = torch.arange(self.__len__())
        is_training = torch.tensor([bool(i.item() in training_ids) for i in ids])
        training_indices = indices[is_training].tolist()
        validation_indices = indices[~is_training].tolist()

        # Honour dataset_size by trimming each side proportionally, keeping the
        # same overall budget semantics as split_dataset_80_20.
        n_training = min(len(training_indices), int(dataset_size * share_training))
        n_validation = min(
            len(validation_indices), int(dataset_size * (1 - share_training))
        )

        return (
            torch.utils.data.Subset(self, training_indices[:n_training]),
            torch.utils.data.Subset(self, validation_indices[:n_validation]),
        )

    def split_dataset_shares(self, dataset_size, seed, shares=None):
        if shares is None:
            shares = [0.8, 0.2]
        assert len(shares) == 2
        if seed is None:
            seed = torch.randint(low=1000000, high=100000000, size=(1,)).item()

        assert dataset_size <= self.__len__()

        dataset_training, dataset_validation, _ = torch.utils.data.random_split(
            dataset=self,
            lengths=[
                int(dataset_size * shares[0]),
                int(dataset_size * shares[1]),
                self.__len__() - dataset_size,
            ],
            generator=torch.Generator().manual_seed(seed),
        )
        return dataset_training, dataset_validation

    def sample_dataset_size(self, dataset_size, seed):
        if seed is None:
            seed = torch.randint(low=1000000, high=100000000, size=(1,)).item()

        assert dataset_size <= self.__len__()

        dataset_training, _ = torch.utils.data.random_split(
            dataset=self,
            lengths=[
                dataset_size,
                self.__len__() - dataset_size,
            ],
            generator=torch.Generator().manual_seed(seed),
        )
        return dataset_training

    def update_predictions_and_errors(self, state_prediction, d_dt_state_prediction):
        self.state_prediction = state_prediction.detach().clone()
        self.d_dt_state_prediction = d_dt_state_prediction.detach().clone()

        self.update_function_prediction = self.component_model.update_function(
            time=self.time,
            state=self.state_prediction,
            control_input=self.control_input,
            theta=self.theta_result,
            V=self.V_result,
        )

        self.state_error = self.state_prediction - self.state_result
        self.lhs_error = self.d_dt_state_prediction - self.d_dt_state_result
        self.rhs_error = self.update_function_prediction - self.d_dt_state_result
        self.physics_error = (
            self.d_dt_state_prediction - self.update_function_prediction
        )

        self.prediction_updated = True

    def export_dataset(self, component):
        export_dataset = dict(
            {
                "time": self.time.numpy(),
                "radius": torch.linalg.norm(
                    (self.state_initial - self.state_equilibrium)
                    * component.scale_to_norm,
                    ord=2,
                    dim=1,
                    keepdim=True,
                ).numpy(),
                "error": self.state_error.numpy(),
                "error_normed_L2": torch.linalg.norm(
                    self.state_error * component.scale_to_norm,
                    ord=2,
                    dim=1,
                    keepdim=True,
                ).numpy(),
                "error_normed_L1": torch.linalg.norm(
                    self.state_error * component.scale_to_norm,
                    ord=1,
                    dim=1,
                    keepdim=True,
                ).numpy(),
                "error_normed_LInf": torch.linalg.norm(
                    self.state_error * component.scale_to_norm,
                    ord=torch.inf,
                    dim=1,
                    keepdim=True,
                ).numpy(),
            }
        )
        return export_dataset

    @classmethod
    def from_dataset_name(cls, dataset_name, data_path):
        dataset_raw = load_dataset_raw(dataset_name=dataset_name, data_path=data_path)
        return cls(dataset=dataset_raw)
