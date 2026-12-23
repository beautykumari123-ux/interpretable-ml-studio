# MySQL experiment storage

## 1. Create database and user

```sql
CREATE DATABASE attrition_ml;
CREATE USER 'attrition_app'@'localhost' IDENTIFIED BY 'your_password';
GRANT ALL PRIVILEGES ON attrition_ml.* TO 'attrition_app'@'localhost';
FLUSH PRIVILEGES;
```

Or run `docs/schema.sql` after creating the database.

## 2. Configure `.env` (project root, not committed)

```env
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_USER=attrition_app
MYSQL_PASSWORD=your_password
MYSQL_DATABASE=attrition_ml
```

## 3. Run the application

```powershell
python -m interpretable_ml_studio
```

On startup the app creates tables if missing (`ensure_schema`) and saves four experiment
rows (LR/tree × holdout + 5-fold CV means).

If `.env` is missing, training still runs; MySQL persistence is skipped with a console message.