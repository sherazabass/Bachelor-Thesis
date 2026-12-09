import pathlib
import pickle


def save_dataset_raw(dataset_raw, dataset_name, data_path=None):
    """Save a dataset as <dataset_name>.pkl without ever overwriting an existing file.

    If a dataset with this name already exists (for example one of the thesis datasets),
    the new one is saved as <dataset_name>_v2.pkl, _v3.pkl, ... instead. The name that was
    actually used is printed and returned.
    """
    if data_path is None:
        data_path = pathlib.Path(__file__).parent
    data_path = pathlib.Path(data_path)

    saved_name = dataset_name
    version = 2
    while (data_path / f"{saved_name}.pkl").exists():
        saved_name = f"{dataset_name}_v{version}"
        version += 1

    # "xb" fails instead of overwriting, in case the file appeared in the meantime
    with open(data_path / f"{saved_name}.pkl", "xb") as file_path:
        pickle.dump(dataset_raw, file_path)

    if saved_name != dataset_name:
        print(f'Dataset "{dataset_name}" already exists and was not overwritten. Saved the new one as "{saved_name}".')
    else:
        print(f'Saved dataset "{dataset_name}".')
    return saved_name


def load_dataset_raw(dataset_name, data_path=None):
    if data_path is None:
        data_path = pathlib.Path(__file__).parent

    dataset_file_path = data_path / f"{dataset_name}.pkl"

    with open(dataset_file_path, "rb") as file_path:
        dataset_raw = pickle.load(file_path)

    return dataset_raw
