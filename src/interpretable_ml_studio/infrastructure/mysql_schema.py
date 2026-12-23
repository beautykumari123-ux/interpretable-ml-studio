"""DDL for experiment tracking tables."""

CREATE_EXPERIMENTS_TABLE = """
CREATE TABLE IF NOT EXISTS experiments (
    id INT AUTO_INCREMENT PRIMARY KEY,
    problem_id VARCHAR(64) NOT NULL,
    algorithm VARCHAR(64) NOT NULL,
    evaluation_type VARCHAR(32) NOT NULL,
    n_splits INT NULL,
    train_size INT NULL,
    test_size INT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
"""

CREATE_HYPERPARAMETERS_TABLE = """
CREATE TABLE IF NOT EXISTS hyperparameters (
    id INT AUTO_INCREMENT PRIMARY KEY,
    experiment_id INT NOT NULL,
    name VARCHAR(64) NOT NULL,
    value VARCHAR(255) NOT NULL,
    CONSTRAINT fk_hyperparameters_experiment
        FOREIGN KEY (experiment_id) REFERENCES experiments(id)
        ON DELETE CASCADE
)
"""

CREATE_METRICS_TABLE = """
CREATE TABLE IF NOT EXISTS metrics (
    id INT AUTO_INCREMENT PRIMARY KEY,
    experiment_id INT NOT NULL,
    name VARCHAR(32) NOT NULL,
    value DOUBLE NOT NULL,
    CONSTRAINT fk_metrics_experiment
        FOREIGN KEY (experiment_id) REFERENCES experiments(id)
        ON DELETE CASCADE
)
"""

CREATE_FEATURE_INSIGHTS_TABLE = """
CREATE TABLE IF NOT EXISTS feature_insights (
    id INT AUTO_INCREMENT PRIMARY KEY,
    experiment_id INT NOT NULL,
    feature_name VARCHAR(128) NOT NULL,
    importance DOUBLE NOT NULL,
    CONSTRAINT fk_feature_insights_experiment
        FOREIGN KEY (experiment_id) REFERENCES experiments(id)
        ON DELETE CASCADE
)
"""

SCHEMA_STATEMENTS: tuple[str, ...] = (
    CREATE_EXPERIMENTS_TABLE,
    CREATE_HYPERPARAMETERS_TABLE,
    CREATE_METRICS_TABLE,
    CREATE_FEATURE_INSIGHTS_TABLE,
)