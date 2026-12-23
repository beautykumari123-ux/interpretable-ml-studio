from interpretable_ml_studio.application.experiment_record import ExperimentRecord
from interpretable_ml_studio.infrastructure.repositories.experiment_repository import (
    InMemoryExperimentRepository,
)


def test_in_memory_repository_assigns_incrementing_ids() -> None:
    repository = InMemoryExperimentRepository()
    record = ExperimentRecord(
        problem_id="employee_attrition",
        algorithm="logistic_regression",
        evaluation_type="holdout_test",
        hyperparameters={"learning_rate": "0.1"},
        metrics={"accuracy": 0.86},
        train_size=100,
        test_size=25,
    )
    first_id = repository.save(record)
    second_id = repository.save(record)
    assert first_id == 1
    assert second_id == 2
    assert len(repository.records) == 2