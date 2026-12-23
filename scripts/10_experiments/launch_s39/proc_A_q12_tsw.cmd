@echo off
rem S39 process A: Credit Card, tag q12_tsw, seeds 0..9 (plan docs/03_protocols/06_audit_response_plan_v18b.md section 1).
rem Started detached by launch.ps1 -Proc A. Standard output goes to results\log_q12_tsw_p1.txt, errors to .err.txt.
rem The interpreter is S39_PYTHON if set, otherwise the aimlab conda environment.
setlocal
set "PYTHONIOENCODING=utf-8"
if not defined S39_PYTHON set "S39_PYTHON=python"
pushd "%~dp0..\..\.."
set "LOG=results\log_q12_tsw_p1.txt"
set "ERR=results\log_q12_tsw_p1.err.txt"
if exist "%LOG%" (popd & exit /b 2)
if exist "%ERR%" (popd & exit /b 2)
if not exist "%S39_PYTHON%" (popd & exit /b 3)
echo start %DATE% %TIME% > "%LOG%"
"%S39_PYTHON%" -u scripts\10_experiments\run_cw_train.py --tag q12_tsw --seeds 0 1 2 3 4 5 6 7 8 9 >> "%LOG%" 2> "%ERR%"
set "RC=%ERRORLEVEL%"
echo end %DATE% %TIME% exit %RC% >> "%LOG%"
popd
exit /b %RC%
