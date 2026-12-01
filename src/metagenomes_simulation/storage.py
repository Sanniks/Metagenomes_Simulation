"""Storage for simulation and analysis results."""

import pickle
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from pprint import pprint

import numpy as np

from metagenomes_simulation.__version__ import __version__


class Storage:
    """Store and retrieve simulation and analysis checkpoints.

    Experiments are organized by topic and identified by their parameters.
    If an experiment with matching parameters already exists, its checkpoint
    is reused. Otherwise, a new timestamped directory is created.

    Results and metadata are serialized using pickle.

    Attributes:
        topic (str): Experiment topic.
        topic_dir (Path): Directory containing experiments for the topic.
        path (Path): Directory of the current experiment.
        metadata (dict): Experiment parameters, description and timestamps.
        Notes: Only load checkpoints from trusted sources, since pickle
            deserialization can execute arbitrary code. Concurrent writes to
            the same checkpoint are not supported.
    """

    def __init__(
        self,
        topic,
        parameters,
        description="",
        root="results",
        force_new=False,
    ):
        """Initialize or recover an experiment checkpoint.

        Search for an existing experiment with matching parameters. If none
        is found, create a new timestamped experiment directory and
        initialize its metadata.

        Args:
            topic (str): Topic used to organize experiment directories.
            parameters (dict): Parameters identifying the experiment.
            description (str, optional): Description of the experiment.
                Defaults to an empty string.
            root (str or Path, optional): Root directory for stored
                experiments. Defaults to "results".
            force_new (bool): Create a new experiment directory even if an
                experiment with matching parameters already exists. Defaults
                to False.
        """
        self.topic = topic
        self.topic_dir = Path(root) / topic

        # Search for an existing experiment
        if not force_new:
            latest_path = None
            latest_metadata = None

            for path in sorted(self.topic_dir.glob("*"), reverse=True):
                # Look for a metadata file
                metadata_path = path / "metadata.pkl"
                if not metadata_path.is_file():
                    # If not found create one
                    continue

                # If found, load metadata
                with open(metadata_path, "rb") as f:
                    metadata = pickle.load(f)

                # Skip experiments with different parameters
                if not self._parameters_equal(
                    metadata["parameters"], parameters
                ):
                    continue

                # Select the most recently updated checkpoint
                if latest_metadata is None or datetime.fromisoformat(
                    metadata["updated_at"]
                ) > datetime.fromisoformat(latest_metadata["updated_at"]):
                    latest_path = path
                    latest_metadata = metadata

            if latest_metadata is not None:
                self.path = latest_path
                self.metadata = latest_metadata

                print(f"[checkpoint found] {self.path}")
                return

        # Create a new experiment
        now = datetime.now().astimezone()
        date = now.strftime("%Y-%m-%d")
        time = now.strftime("%H-%M-%S")

        self.path = self.topic_dir / f"{date}_{time}"

        # Avoid overwriting another experiment
        index = 1

        while self.path.exists():
            self.path = self.topic_dir / f"{date}_{time}_{index}"
            index += 1

        self.path.mkdir(parents=True)

        # Create experiment metadata
        self.metadata = {
            "topic": topic,
            "description": description,
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
            "parameters": deepcopy(parameters),
            "package_version": __version__,
        }

        self._save_metadata()

    @staticmethod
    def _parameters_equal(a, b):
        """Recursively compare two experiment parameter values.

        Supports nested dictionaries, NumPy arrays, lists, tuples and scalar
        values. Lists and tuples are compared element by element.

        Args:
            a (object): First parameter value.
            b (object): Second parameter value.

        Returns:
            bool: Whether the parameter values are equal.
        """
        # Compare dictionaries
        if isinstance(a, dict) and isinstance(b, dict):
            if a.keys() != b.keys():
                return False

            for key in a:
                if not Storage._parameters_equal(a[key], b[key]):
                    return False

            return True

        # Compare arrays
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            return np.array_equal(a, b)

        # Compare lists and tuples
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            if len(a) != len(b):
                return False

            for x, y in zip(a, b, strict=True):
                if not Storage._parameters_equal(x, y):
                    return False

            return True

        # Compare simple values
        return a == b

    @staticmethod
    def _write_file(path, value):
        """Serialize a value to a file using temporary-file replacement.

        Write the serialized value to a temporary file before replacing the
        destination file, reducing the risk of incomplete checkpoints.

        Args:
            path (Path): Destination file path.
            value (object): Pickle-serializable value to store.
        """
        path.parent.mkdir(parents=True, exist_ok=True)

        # Write to a temporary file first
        temporary_path = path.with_suffix(".tmp")

        with open(temporary_path, "wb") as f:
            pickle.dump(value, f)

        # Replace the final file
        temporary_path.replace(path)

    def _save_metadata(self):
        """Serialize the current experiment metadata to disk."""
        self._write_file(
            self.path / "metadata.pkl",
            self.metadata,
        )

    def save(self, key, value):
        """Save a result and update the experiment metadata.

        An existing result with the same key is overwritten. Nested keys can
        be used to organize results into subdirectories.

        Args:
            key (str): Identifier of the result, without the file extension.
                May contain relative subdirectories within the data
                directory.
            value (object): Pickle-serializable result to store.
        """
        path = self.path / "data" / f"{key}.pkl"

        self._write_file(path, value)

        # Update metadata
        self.metadata["updated_at"] = datetime.now().astimezone().isoformat()

        self._save_metadata()

    def get(self, key):
        """Load a previously stored result.

        Args:
            key (str): Identifier of the stored result.

        Returns:
            object: Deserialized result associated with the key.

        Raises:
            `FileNotFoundError`: If the requested result does not exist.
        """
        path = self.path / "data" / f"{key}.pkl"

        with open(path, "rb") as f:
            return pickle.load(f)

    def has(self, key):
        """Check whether a result is stored in the current checkpoint.

        Args:
            key (str): Identifier of the result.

        Returns:
            bool: True if the corresponding result file exists, False
                otherwise.
        """
        path = self.path / "data" / f"{key}.pkl"

        return path.is_file()

    def keys(self):
        """List the identifiers of all stored results.

        Search the experiment data directory recursively and return relative
        paths without the pickle file extension.

        Returns:
            list[str]: Stored result identifiers, sorted by file path.
        """
        keys = []
        data_path = self.path / "data"

        for path in sorted(data_path.rglob("*.pkl")):
            relative_path = path.relative_to(data_path)
            key = relative_path.with_suffix("").as_posix()
            keys.append(key)

        return keys

    def load(self):
        """Load all results and metadata from the current checkpoint.

        Returns:
            dict: Dictionary containing experiment metadata under "metadata"
                and stored results under "data".
        """
        data = {}

        for key in self.keys():
            data[key] = self.get(key)

        return {
            "metadata": self.metadata,
            "data": data,
        }

    def get_or_compute(self, key, compute):
        """Retrieve a cached result or compute and store it.

        The callable is executed only if no result with the requested key
        exists in the current checkpoint.

        Args:
            key (str): Identifier of the result.
            compute (Callable): Function accepting no arguments and
                returning a pickle-serializable result.

        Returns:
            object: Previously stored or newly computed result.
        """
        if self.has(key):
            print(f"[cached] {key}")
            return self.get(key)

        print(f"[compute] {key}")

        result = compute()
        self.save(key, result)

        return result

    @classmethod
    def from_path(cls, path):
        """Recover an existing checkpoint from its directory.

        Reconstruct a Storage instance directly from saved metadata, without
        searching for matching experiment parameters or creating a new
        experiment directory.

        Args:
            path (str or Path): Path to the experiment directory.

        Returns:
            Storage: Recovered experiment checkpoint.

        Raises:
            `FileNotFoundError`: If the checkpoint metadata file does not
                    exist.
        """
        storage = cls.__new__(cls)
        storage.path = Path(path)

        with open(storage.path / "metadata.pkl", "rb") as f:
            storage.metadata = pickle.load(f)

        storage.topic = storage.metadata["topic"]
        storage.topic_dir = storage.path.parent

        return storage

    def info(self):
        """Print the checkpoint path, metadata and stored result keys."""
        print(f"Checkpoint: {self.path}")

        print("\nMetadata:")
        pprint(self.metadata)

        print("\nSaved data:")

        for key in self.keys():
            print(f"  {key}")
