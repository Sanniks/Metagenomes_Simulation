"""Tests for experiment storage and checkpoint recovery."""

import numpy as np
import pandas as pd
import pytest

from metagenomes_simulation.storage import Storage

parameters = {
    "community_blocks": [5, 5],
    "n_sample": 100,
    "thresholds": np.array([0.1, 0.3, 0.5]),
    "random_seed": 1234,
}

# -----------------------------------------
# TEST __init__
# -----------------------------------------


def test_storage_creation(tmp_path):
    """This tests the creation of a storage directory.

    GIVEN: a topic and a set of experiment parameters
    WHEN: I create a Storage object
    THEN: the experiment directory and metadata file are created
    """
    storage = Storage(
        topic="dimensionality",
        parameters=parameters,
        description="Dimensionality analysis",
        root=tmp_path,
    )

    assert storage.path.is_dir()
    assert (storage.path / "metadata.pkl").is_file()


def test_storage_metadata(tmp_path):
    """This tests the creation of experiment metadata.

    GIVEN: a topic, parameters and a description
    WHEN: I create a Storage object
    THEN: all expected metadata are available
    """
    storage = Storage(
        topic="dimensionality",
        parameters=parameters,
        description="Dimensionality analysis",
        root=tmp_path,
    )

    expected_keys = {
        "topic",
        "description",
        "created_at",
        "updated_at",
        "parameters",
        "package_version",
    }

    assert set(storage.metadata) == expected_keys
    assert storage.metadata["topic"] == "dimensionality"
    assert storage.metadata["description"] == "Dimensionality analysis"

    assert Storage._parameters_equal(
        storage.metadata["parameters"], parameters
    )


# -----------------------------------------
# TEST _parameters_equal
# -----------------------------------------


@pytest.mark.parametrize(
    "a, b, expected",
    [
        (1, 1, True),
        (1, 2, False),
        ({"a": 1}, {"a": 1}, True),
        ({"a": 1}, {"a": 2}, False),
        (np.array([1, 2]), np.array([1, 2]), True),
        (np.array([1, 2]), np.array([1, 3]), False),
    ],
)
def test_storage_parameters_equal(a, b, expected):
    """This tests the comparison of experiment parameters.

    GIVEN: two sets of parameters
    WHEN: I compare them
    THEN: the expected equality result is returned
    """
    assert Storage._parameters_equal(a, b) == expected


# -----------------------------------------
# TEST save and load_key
# -----------------------------------------


def test_storage_save_and_load_key(tmp_path):
    """This tests the saving and loading of simulation results.

    GIVEN: a Storage object and a dataframe
    WHEN: I save and retrieve the dataframe
    THEN: the original dataframe is returned
    """
    storage = Storage(
        topic="dimensionality",
        parameters=parameters,
        description="Dimensionality analysis",
        root=tmp_path,
    )

    data = pd.DataFrame(
        {
            "rmse": [0.1, 0.2, 0.3],
            "f1": [0.8, 0.7, 0.6],
        }
    )

    storage.save("results", data)

    result = storage.load_key("results")

    pd.testing.assert_frame_equal(result, data)


# -----------------------------------------
# TEST exists
# -----------------------------------------


def test_storage_exists(tmp_path):
    """This tests the existence of saved results.

    GIVEN: a Storage object
    WHEN: I check for a result after saving it
    THEN: the result is found after saving
    """
    storage = Storage(
        topic="dimensionality",
        parameters=parameters,
        description="Dimensionality analysis",
        root=tmp_path,
    )

    storage.save("result", 42)

    assert storage.exists("result")


# -----------------------------------------
# TEST resume computation
# -----------------------------------------


def test_storage_resume(tmp_path):
    """This tests the automatic recovery of an existing experiment.

    GIVEN: an experiment containing a saved result
    WHEN: I create another Storage object with identical parameters
    THEN: the existing experiment and its results are recovered
    """
    storage_1 = Storage(
        topic="dimensionality",
        parameters=parameters,
        description="Dimensionality analysis",
        root=tmp_path,
    )
    storage_1.save("result", 42)

    storage_2 = Storage(
        topic="dimensionality",
        parameters=parameters,
        description="Dimensionality analysis",
        root=tmp_path,
    )

    assert storage_1.path == storage_2.path
    assert storage_2.exists("result")
    assert storage_2.load_key("result") == 42


# -----------------------------------------
# TEST is_dir
# -----------------------------------------


def test_storage_different_parameters(tmp_path):
    """This tests the separation of different experiments.

    GIVEN: two different sets of experiment parameters
    WHEN: I create two Storage objects with the same topic
    THEN: two separate experiment directories are created
    """
    storage_1 = Storage(
        topic="dimensionality",
        parameters={"n_sample": 100},
        description="Dimensionality analysis",
        root=tmp_path,
    )

    storage_2 = Storage(
        topic="dimensionality",
        parameters={"n_sample": 200},
        description="Dimensionality analysis",
        root=tmp_path,
    )

    assert storage_1.path != storage_2.path
    assert storage_1.path.is_dir()
    assert storage_2.path.is_dir()


# -----------------------------------------
# TEST from_path
# -----------------------------------------


def test_storage_from_path(tmp_path):
    """This tests the loading of an experiment from its path.

    GIVEN: an existing experiment with saved results
    WHEN: I load it directly from its directory
    THEN: its metadata and results are recovered
    """
    storage = Storage(
        topic="dimensionality",
        parameters=parameters,
        description="Dimensionality analysis",
        root=tmp_path,
    )
    storage.save("result", 12909)

    loaded_storage = Storage.from_path(storage.path)

    assert loaded_storage.path == storage.path
    assert loaded_storage.topic == storage.topic
    assert loaded_storage.load_key("result") == 12909
    assert Storage._parameters_equal(loaded_storage.metadata, storage.metadata)


# -----------------------------------------
# TEST keys
# -----------------------------------------


def test_storage_keys(tmp_path):
    """Test the retrieval of stored result keys.

    GIVEN: a checkpoint containing two results
    WHEN: I retrieve the stored keys
    THEN: both result identifiers are returned
    """
    storage = Storage(
        topic="test",
        parameters=parameters,
        root=tmp_path,
    )

    storage.save("result_1", 10)
    storage.save("result_2", 20)

    assert storage.keys() == ["result_1", "result_2"]


# -----------------------------------------
# TEST load_all
# -----------------------------------------


def test_storage_load_all(tmp_path):
    """This tests the loading of all experiment data.

    GIVEN: an experiment containing multiple saved results
    WHEN: I load the complete experiment
    THEN: all metadata and results are returned
    """
    storage = Storage(
        topic="dimensionality",
        parameters=parameters,
        description="Dimensionality analysis",
        root=tmp_path,
    )
    storage.save("result_1", 10)
    storage.save("result_2", 20)

    record = storage.load_all()

    assert set(record) == {"metadata", "data"}
    assert record["data"] == {"result_1": 10, "result_2": 20}
    assert Storage._parameters_equal(record["metadata"], storage.metadata)


# -----------------------------------------
# TEST info
# -----------------------------------------


def test_storage_info(tmp_path, capsys):
    """This tests the display of experiment information.

    GIVEN: an experiment containing saved results
    WHEN: I display its information
    THEN: the metadata and result keys are printed
    """
    storage = Storage(
        topic="dimensionality",
        parameters=parameters,
        description="Dimensionality analysis",
        root=tmp_path,
    )
    storage.save("test", 42)
    storage.info()

    output = capsys.readouterr().out

    assert "Metadata:" in output
    assert "dimensionality" in output
    assert "test" in output


# -----------------------------------------
# TEST force_new parameter
# -----------------------------------------


def test_storage_force_new(tmp_path):
    """Test the forced creation of a new checkpoint.

    GIVEN: an existing checkpoint with saved results
    WHEN: I create a Storage object with force_new=True
    THEN: a new checkpoint is created without deleting old results
    """
    storage_1 = Storage(
        topic="dimensionality", parameters=parameters, root=tmp_path
    )

    storage_1.save("result", 20)

    storage_2 = Storage(
        topic="dimensionality",
        parameters=parameters,
        root=tmp_path,
        force_new=True,
    )

    assert storage_1.path != storage_2.path
    assert storage_1.path.is_dir()
    assert storage_2.path.is_dir()
    assert storage_1.load_key("result") == 20
    assert not storage_2.exists("result")


# -----------------------------------------
# TEST keys
# -----------------------------------------


def test_storage_resume_latest(tmp_path):
    """Test the recovery of the most recent checkpoint.

    GIVEN: two checkpoints with identical parameters
    WHEN: I initialize Storage without forcing a new checkpoint
    THEN: the most recently updated checkpoint is recovered
    """
    storage_1 = Storage(
        topic="dimensionality",
        parameters=parameters,
        root=tmp_path,
    )

    storage_2 = Storage(
        topic="dimensionality",
        parameters=parameters,
        root=tmp_path,
        force_new=True,
    )

    storage_1.metadata["updated_at"] = "2026-01-02T10:00:00+00:00"
    storage_2.metadata["updated_at"] = "2026-01-01T10:00:00+00:00"

    storage_1._save_metadata()
    storage_2._save_metadata()

    recovered_storage = Storage(
        topic="dimensionality",
        parameters=parameters,
        root=tmp_path,
    )

    assert recovered_storage.path == storage_1.path
