@echo off
echo ==========================================
echo Running Voyage Analytics ML Pipeline
echo ==========================================
echo.

echo [1/4] Running Data Preparation...
.venv\Scripts\python src/data_prep.py
if %ERRORLEVEL% neq 0 (
    echo Error in data prep! Exiting...
    pause
    exit /b %ERRORLEVEL%
)
echo.

echo [2/4] Training Flight Price Regressor...
.venv\Scripts\python src/train_regression.py
if %ERRORLEVEL% neq 0 (
    echo Error in regression training! Exiting...
    pause
    exit /b %ERRORLEVEL%
)
echo.

echo [3/4] Training User Gender Classifier...
.venv\Scripts\python src/train_classification.py
if %ERRORLEVEL% neq 0 (
    echo Error in classification training! Exiting...
    pause
    exit /b %ERRORLEVEL%
)
echo.

echo [4/4] Training Hotel Recommender...
.venv\Scripts\python src/train_recommender.py
if %ERRORLEVEL% neq 0 (
    echo Error in recommender training! Exiting...
    pause
    exit /b %ERRORLEVEL%
)
echo.

echo ==========================================
echo Pipeline Executed Successfully!
echo All models trained and saved to models/
echo ==========================================
pause
