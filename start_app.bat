@echo off
echo Starting Encrypted Traffic Classifier Web Interface...
echo Open your browser at http://localhost:8501 once the server is ready.
echo.
streamlit run app.py --server.port 8501
pause
