@echo off
rem S39 small-task slot 3 of 3 (plan docs/03_protocols/06_audit_response_plan_v18b.md section 1, execution step (2)).
rem MAGIC (tag mg_tsw) seeds 14..19 first; when it has ended, Spambase (tag sb_tsw) seeds 14..19 in the same slot.
rem Logs: results\log_mg_tsw_p3.txt and results\log_sb_tsw_p3.txt (+ .err.txt). Started detached (Win32_Process Create).
setlocal
set "PYTHONIOENCODING=utf-8"
if not defined S39_PYTHON set "S39_PYTHON=python"
pushd "%~dp0..\..\.."
set "SEEDS=14 15 16 17 18 19"
set "LOG1=results\log_mg_tsw_p3.txt"
set "ERR1=results\log_mg_tsw_p3.err.txt"
set "LOG2=results\log_sb_tsw_p3.txt"
set "ERR2=results\log_sb_tsw_p3.err.txt"
if exist "%LOG1%" (popd & exit /b 2)
if exist "%ERR1%" (popd & exit /b 2)
if exist "%LOG2%" (popd & exit /b 2)
if exist "%ERR2%" (popd & exit /b 2)
if not exist "%S39_PYTHON%" (popd & exit /b 3)
echo start %DATE% %TIME% > "%LOG1%"
"%S39_PYTHON%" -u scripts\10_experiments\run_cw_train.py --tag mg_tsw --seeds %SEEDS% >> "%LOG1%" 2> "%ERR1%"
set "RC1=%ERRORLEVEL%"
echo end %DATE% %TIME% exit %RC1% >> "%LOG1%"
echo start %DATE% %TIME% > "%LOG2%"
"%S39_PYTHON%" -u scripts\10_experiments\run_cw_train.py --tag sb_tsw --seeds %SEEDS% >> "%LOG2%" 2> "%ERR2%"
set "RC2=%ERRORLEVEL%"
echo end %DATE% %TIME% exit %RC2% >> "%LOG2%"
popd
if not "%RC1%"=="0" exit /b %RC1%
exit /b %RC2%
