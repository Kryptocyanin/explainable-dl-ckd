@echo off
echo ============================================
echo FORCE RETRAIN - FIX STAGE 3 ISSUE
echo ============================================
echo.
echo This will:
echo 1. Delete ALL old models
echo 2. Retrain with FIXED algorithm
echo 3. You will see VARIED predictions
echo.
pause

echo.
echo [STEP 1] Deleting old models...
del /Q models\*.* 2>nul
del /Q data\*.* 2>nul
echo [OK] Old models deleted!

echo.
echo [STEP 2] Starting training with FIXED algorithm...
echo.
python run_ckd_workflow.py

echo.
echo ============================================
echo DONE! Now test predictions.
echo ============================================
pause
