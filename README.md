# UrbanFlow - Water Demand & Drought Severity Prediction

UrbanFlow is a machine learning-powered web application that forecasts municipal water demand and classifies drought severity based on meteorological, climate, and reservoir data.

---

## Project Architecture

- **Backend**: Flask web server (`backend/app.py`) providing REST API endpoints (`/schema`, `/predict`, `/health`) and serving the frontend.
- **Machine Learning Models**:
  - `demand_model.pkl`: Random Forest Regressor predicting water demand.
  - `drought_model.pkl`: Random Forest Classifier predicting drought severity level.
  - `drought_label_encoder.pkl`: Label encoder for categorical drought levels.
- **Frontend**: Lightweight dynamic web interface (`frontend/front.html`) that queries model schemas dynamically and displays real-time prediction outputs.

---

## Prerequisites

- Python 3.10+ installed
- Windows PowerShell or Command Prompt

---

## Setup Instructions

### 1. Open Terminal in Project Root
Make sure your terminal is opened in the project folder:
```powershell
cd "c:\Users\vasuk\Desktop\final ty water"
```

### 2. Activate Virtual Environment
Use the existing virtual environment:

- **PowerShell**:
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
  *(If you get a script execution policy error, run: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` then activate again)*

- **Command Prompt (CMD)**:
  ```cmd
  .venv\Scripts\activate.bat
  ```

### 3. Install Dependencies (if not already installed)
```bash
pip install -r requirements.txt
```

---

## How to Run Backend & Frontend

The Flask backend is configured to serve both the API endpoints and the frontend interface together.

### Step 1: Start the Backend Server
Run the following command from the project root:

```bash
python backend/app.py
```

You should see output similar to:
```
 * Serving Flask app 'app'
 * Debug mode: on
 * Running on http://127.0.0.1:5000
Press CTRL+C to quit
```

### Step 2: Open the Web Application
Open your web browser (Chrome, Edge, Firefox, etc.) and navigate to:

```
http://127.0.0.1:5000/
```

> **Important Note:**  
> Do **not** open `frontend/front.html` directly by double-clicking it or using VS Code Live Server. The webpage uses relative endpoints (`/schema` and `/predict`), so it must be accessed through the Flask server URL (`http://127.0.0.1:5000/`) to connect to the backend.

---

## How to Use the Web App

1. Once the page loads at `http://127.0.0.1:5000/`, the frontend will automatically fetch the model's required input fields from `/schema`.
2. Fill in the numeric values for each parameter:
   - `Mumbai Population`
   - `Rainfall (mm / month)`
   - `Temperature (°C)`
   - `Available Water Supply (MLD)`
3. Click the **Predict** button.
4. The output will display:
   - **`predicted_demand_mld`**: Predicted water demand in MLD.
   - **`drought_severity`**: Predicted drought classification (Normal, Mild, Moderate, Severe).
   - **`drought_probabilities`**: Confidence percentages for each drought class.
   - **`available_supply_mld`**: Available water supply in MLD.
   - **`total_demand_mld`**: Total municipal demand in MLD.
   - **`supply_deficit_mld`**: Supply deficit in MLD.
   - **`water_allocation`**: Sector-wise allocation table showing priority-based water distribution.

---

## API Endpoints Reference

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` | `GET` | Serves `frontend/front.html` |
| `/schema` | `GET` | Returns list of required input feature fields dynamically inspected from the models |
| `/predict` | `POST` | Accepts JSON with feature values and returns predictions |
| `/health` | `GET` | Health check endpoint returning `{"status": "ok"}` |

---

## Project Directory Structure

```
final ty water/
├── backend/
│   ├── app.py                # Flask application & API routes
│   ├── model/                # Pickled machine learning models
│   │   ├── demand_model.pkl
│   │   ├── drought_model.pkl
│   │   └── drought_label_encoder.pkl
│   └── scripts/
│       └── clean_data.py     # Data processing pipeline
├── data/                     # Raw and processed datasets
├── frontend/
│   └── front.html            # Web interface
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation & run guide
```

---

## Troubleshooting

- **Error: "Backend connection failed"**:
  - Ensure `python backend/app.py` is actively running in your terminal.
  - Make sure you visited `http://127.0.0.1:5000/` and did not open `front.html` as a local file (`file:///...`).
- **Error: "Missing required inputs"**:
  - Ensure all 12 input boxes have numbers filled in before clicking **Predict**.
- **Port 5000 in use**:
  - If another program is using port 5000, you can specify a different port in `backend/app.py` by changing the last line to:
    ```python
    app.run(debug=True, port=5001)
    ```
    and access it at `http://127.0.0.1:5001/`.
